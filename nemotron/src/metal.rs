use crate::{
    Model, Result,
    model::EncoderCache,
    objc::{self, Id, Object, Pool, msg},
};
use std::{
    cell::Cell,
    collections::HashMap,
    ptr,
    sync::{Arc, Mutex},
};

#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    fn MTLCopyAllDevices() -> Id;
}
#[link(name = "MetalPerformanceShaders", kind = "framework")]
unsafe extern "C" {
    fn MPSSupportsMTLDevice(device: Id) -> bool;
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Size {
    width: usize,
    height: usize,
    depth: usize,
}
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Params {
    n: u32,
    d: u32,
    t: u32,
    f: u32,
    c: u32,
    k: u32,
    left: u32,
    valid: u32,
    right: u32,
    mode: u32,
    prompt: u32,
    prompts: u32,
    scale: f32,
}
#[derive(Clone)]
pub(crate) struct Buffer {
    object: Arc<Object>,
    pub len: usize,
}
impl Buffer {
    fn id(&self) -> Id {
        self.object.0
    }
}
struct Weight {
    buffer: Buffer,
    dims: Vec<usize>,
    q8: Option<Buffer>,
}
pub(crate) struct Metal {
    device: Object,
    queue: Object,
    unified: bool,
    pipelines: HashMap<String, Object>,
    weights: HashMap<String, Weight>,
    scratch: Mutex<Vec<Buffer>>,
    compute: Mutex<()>,
    geometry: Mutex<Option<(usize, bool)>>,
}
pub(crate) struct MetalCache {
    layers: Vec<GpuLayer>,
    filled: usize,
}
struct GpuLayer {
    k: Buffer,
    v: Buffer,
    conv: Buffer,
    pos: Option<Buffer>,
}
fn encoder_weight(name: &str) -> bool {
    name.starts_with("encoder.")
        || name.starts_with("prompt_kernel.")
        || name.starts_with("joint.enc.")
}

pub fn devices() -> Vec<String> {
    let _pool = Pool::new();
    let a = all_devices();
    a.iter()
        .map(|d| objc::description(msg!(d.0,"name"=>Id)))
        .collect()
}
fn all_devices() -> Vec<Object> {
    let array = unsafe { MTLCopyAllDevices() };
    if array.is_null() {
        return Vec::new();
    }
    let array = Object::owned(array);
    let n = msg!(array.0,"count"=>usize);
    let mut devices = Vec::new();
    for i in 0..n {
        devices.push(Object::retained(
            msg!(array.0,"objectAtIndex:"=>Id,i=>usize),
        ));
    }
    devices.sort_by_key(|d| msg!(d.0,"isLowPower"=>i8));
    devices
}
// Preserve --list-gpus numbering for explicit selections, even when a
// dedicated device earlier in the list cannot run MPS.
fn select_device<T>(
    devices: Vec<T>,
    index: Option<usize>,
    supports_mps: impl Fn(&T) -> bool,
) -> Result<(usize, T)> {
    let mut devices = devices.into_iter().enumerate();
    if let Some(index) = index {
        let selected = devices
            .nth(index)
            .ok_or_else(|| native::invalid(format!("Metal device {index} is unavailable")))?;
        if !supports_mps(&selected.1) {
            return Err(native::invalid(format!(
                "Metal device {index} does not support Metal Performance Shaders"
            )));
        }
        return Ok(selected);
    }
    devices
        .find(|(_, device)| supports_mps(device))
        .ok_or_else(|| native::invalid("No compatible Metal device available"))
}

impl Metal {
    pub fn new(index: Option<usize>) -> Result<Self> {
        let _pool = Pool::new();
        let (index, device) = select_device(all_devices(), index, |device| unsafe {
            MPSSupportsMTLDevice(device.0)
        })?;
        let unified = msg!(device.0,"hasUnifiedMemory"=>i8) != 0;
        eprintln!(
            "Metal device {index}: {} ({} memory)",
            objc::description(msg!(device.0,"name"=>Id)),
            if unified { "unified" } else { "dedicated" }
        );
        let queue = msg!(device.0,"newCommandQueue"=>Id);
        if queue.is_null() {
            return Err("Metal command queue unavailable".into());
        }
        let queue = Object::owned(queue);
        let source = objc::string(include_str!("kernels.metal"));
        let options = msg!(msg!(objc::class("MTLCompileOptions"),"alloc"=>Id),"init"=>Id);
        if options.is_null() {
            return Err("Metal compile options allocation failed".into());
        }
        let options = Object::owned(options);
        msg!(options.0,"setFastMathEnabled:"=>(),0i8=>i8);
        let mut error = ptr::null_mut();
        let library = msg!(device.0,"newLibraryWithSource:options:error:"=>Id,source.0=>Id,options.0=>Id,&mut error=>*mut Id);
        if library.is_null() {
            return Err(format!("Metal shader compilation: {}", objc::description(error)).into());
        }
        let library = Object::owned(library);
        let mut pipelines = HashMap::new();
        for name in [
            "matvec",
            "unary",
            "bias",
            "residual",
            "layernorm",
            "glu",
            "depthwise",
            "conv2d",
            "flatten",
            "concatenate",
            "copy_slice",
            "scores",
            "softmax",
            "context",
            "prompt",
        ] {
            let s = objc::string(name);
            let function = msg!(library.0,"newFunctionWithName:"=>Id,s.0=>Id);
            if function.is_null() {
                return Err(format!("Missing Metal kernel {name}").into());
            }
            let f = Object::owned(function);
            let pipeline = msg!(device.0,"newComputePipelineStateWithFunction:error:"=>Id,f.0=>Id,&mut error=>*mut Id);
            if pipeline.is_null() {
                return Err(format!("Metal pipeline {name}: {}", objc::description(error)).into());
            }
            pipelines.insert(name.to_owned(), Object::owned(pipeline));
        }
        Ok(Self {
            device,
            queue,
            unified,
            pipelines,
            weights: HashMap::new(),
            scratch: Mutex::new(Vec::new()),
            compute: Mutex::new(()),
            geometry: Mutex::new(None),
        })
    }

    pub fn upload_encoder(&mut self, weights: &mut native::gguf::Gguf) -> Result<()> {
        let _pool = Pool::new();
        // newBufferWithBytes copies the slice. Release each host tensor as
        // soon as its copy completes, retaining only the CPU decoder.
        for (name, tensor) in weights.tensors.extract_if(|name, _| encoder_weight(name)) {
            let buffer = self.upload(&tensor.data, !self.unified)?;
            drop(tensor.data);
            let q8 = if let Some(q8) = tensor.q8 {
                let id = msg!(self.device.0,"newBufferWithBytes:length:options:"=>Id,q8.as_ptr()=>*const u8,q8.len()=>usize,if self.unified {0usize} else {16usize}=>usize);
                if id.is_null() {
                    return Err("Metal quantized weight allocation failed".into());
                }
                Some(Buffer {
                    object: Arc::new(Object::owned(id)),
                    len: q8.len(),
                })
            } else {
                None
            };
            self.weights.insert(
                name,
                Weight {
                    buffer,
                    dims: tensor.dims,
                    q8,
                },
            );
        }
        Ok(())
    }
    fn allocate(&self, n: usize, private: bool) -> Result<Buffer> {
        let mut scratch = if private {
            Some(self.scratch.lock().unwrap())
        } else {
            None
        };
        if let Some(ref pool) = scratch
            && let Some(b) = pool
                .iter()
                .find(|b| b.len == n && Arc::strong_count(&b.object) == 1)
        {
            return Ok(b.clone());
        }
        let mode = if private { 32usize } else { 0 };
        let id =
            msg!(self.device.0,"newBufferWithLength:options:"=>Id,n.max(1)*4=>usize,mode=>usize);
        if id.is_null() {
            return Err(format!("Metal allocation failed for {} bytes", n * 4).into());
        }
        let b = Buffer {
            object: Arc::new(Object::owned(id)),
            len: n,
        };
        if let Some(ref mut pool) = scratch {
            pool.push(b.clone());
        }
        Ok(b)
    }
    fn upload(&self, data: &[f32], managed: bool) -> Result<Buffer> {
        let mode = if managed { 16usize } else { 0 };
        let id = msg!(self.device.0,"newBufferWithBytes:length:options:"=>Id,data.as_ptr()=>*const f32,data.len().max(1)*4=>usize,mode=>usize);
        if id.is_null() {
            return Err("Metal weight upload failed".into());
        }
        Ok(Buffer {
            object: Arc::new(Object::owned(id)),
            len: data.len(),
        })
    }
    fn weight(&self, name: &str) -> &Buffer {
        &self.weights[name].buffer
    }
    pub fn encode(
        &self,
        m: &Model,
        mel: &[f32],
        prompt: usize,
        right: usize,
        cache: Option<&mut EncoderCache>,
    ) -> Result<Vec<f32>> {
        let _compute = self.compute.lock().unwrap();
        let geometry = (mel.len(), cache.is_some());
        {
            let mut previous = self.geometry.lock().unwrap();
            if *previous != Some(geometry) {
                self.scratch
                    .lock()
                    .unwrap()
                    .retain(|b| Arc::strong_count(&b.object) > 1);
                *previous = Some(geometry);
            }
        }
        let _pool = Pool::new();
        let command = Object::retained(msg!(self.queue.0,"commandBuffer"=>Id));
        let mut graph = Graph {
            metal: self,
            command: command.0,
            encoder: Cell::new(ptr::null_mut()),
        };
        let input = self.upload(mel, false)?;
        let mut x = graph.subsample(m, &input)?;
        let d = m.cfg.d;
        let cached = cache.is_some();
        let mut gpu_cache = None;
        if let Some(c) = cache {
            if c.metal.is_none() {
                c.metal = Some(self.new_cache(m)?);
            }
            gpu_cache = c.metal.as_mut();
            x = graph.slice(&x, 2 * d, x.len - 2 * d)?;
        }
        let t = x.len / d;
        let left = if cached { m.cfg.left } else { 0 };
        let kv = left + t;
        let pos_max = if cached {
            m.cfg.left + t - 1
        } else {
            m.cfg.left + right
        };
        let pos_min = if cached { t - 1 } else { right };
        let pe = &self.weights["encoder.pos_enc.pe"];
        let center = pe.dims[1] / 2;
        let start = (center - pos_max) * d;
        let pos = graph.slice(&pe.buffer, start, (pos_max + pos_min + 1) * d)?;
        for layer in 0..m.cfg.layers {
            let base = format!("encoder.layers.{layer}");
            let n = graph.norm(&format!("{base}.norm_feed_forward1"), &x, d)?;
            x = graph.add(&x, &graph.ff(&format!("{base}.feed_forward1"), &n)?, 0.5)?;
            let n = graph.norm(&format!("{base}.norm_self_att"), &x, d)?;
            let name = format!("{base}.self_attn");
            let q = graph.linear(&format!("{name}.linear_q"), &n)?;
            let k = graph.linear(&format!("{name}.linear_k"), &n)?;
            let v = graph.linear(&format!("{name}.linear_v"), &n)?;
            let mut projected = None;
            if let Some(ref mut c) = gpu_cache {
                let lc = &mut c.layers[layer];
                if lc.pos.is_none() {
                    lc.pos = Some(graph.linear(&format!("{name}.linear_pos"), &pos)?);
                }
            } else {
                projected = Some(graph.linear(&format!("{name}.linear_pos"), &pos)?);
            }
            let p = if let Some(ref c) = gpu_cache {
                c.layers[layer].pos.as_ref().unwrap()
            } else {
                projected.as_ref().unwrap()
            };
            let mut full = None;
            if let Some(ref c) = gpu_cache {
                let lc = &c.layers[layer];
                full = Some((graph.cat(&lc.k, &k)?, graph.cat(&lc.v, &v)?));
            }
            let (keys, values) = if let Some(ref f) = full {
                (&f.0, &f.1)
            } else {
                (&k, &v)
            };
            let valid = if let Some(ref c) = gpu_cache {
                c.filled
            } else {
                m.cfg.left
            };
            let width = if cached {
                kv
            } else {
                ((m.cfg.left / (right + 1) + 1) * (right + 1)).min(t)
            };
            let params = Params {
                n: (t * 8 * width) as u32,
                d: d as u32,
                t: t as u32,
                f: width as u32,
                k: pos_max as u32,
                left: left as u32,
                valid: valid as u32,
                right: right as u32,
                mode: cached as u32,
                ..Params::default()
            };
            let scores = self.allocate(t * 8 * width, true)?;
            graph.kernel(
                "scores",
                &[
                    &q,
                    keys,
                    p,
                    self.weight(&format!("{name}.pos_bias_u")),
                    self.weight(&format!("{name}.pos_bias_v")),
                    &scores,
                ],
                params,
                false,
            );
            graph.kernel(
                "softmax",
                &[&scores],
                Params {
                    n: (t * 8) as u32,
                    ..params
                },
                false,
            );
            let context = self.allocate(t * d, true)?;
            graph.kernel(
                "context",
                &[&scores, values, &context],
                Params {
                    n: (t * d) as u32,
                    ..params
                },
                false,
            );
            x = graph.add(
                &x,
                &graph.linear(&format!("{name}.linear_out"), &context)?,
                1.,
            )?;
            if let Some(ref mut c) = gpu_cache {
                let lc = &mut c.layers[layer];
                lc.k = graph.slice(keys, t * d, left * d)?;
                lc.v = graph.slice(values, t * d, left * d)?;
            }
            let n = graph.norm(&format!("{base}.norm_conv"), &x, d)?;
            let name = format!("{base}.conv");
            let gates = graph.linear(&format!("{name}.pointwise_conv1"), &n)?;
            let glu = self.allocate(t * d, true)?;
            graph.kernel(
                "glu",
                &[&gates, &glu],
                Params {
                    n: (t * d) as u32,
                    d: d as u32,
                    ..Params::default()
                },
                false,
            );
            let zero;
            let history = if let Some(ref c) = gpu_cache {
                &c.layers[layer].conv
            } else {
                zero = self.upload(&vec![0.; (m.cfg.kernel - 1) * d], false)?;
                &zero
            };
            let past = graph.cat(history, &glu)?;
            let dw = self.allocate(t * d, true)?;
            graph.kernel(
                "depthwise",
                &[
                    &past,
                    self.weight(&format!("{name}.depthwise_conv.weight")),
                    &dw,
                ],
                Params {
                    n: (t * d) as u32,
                    d: d as u32,
                    k: m.cfg.kernel as u32,
                    ..Params::default()
                },
                false,
            );
            if self
                .weights
                .contains_key(&format!("{name}.depthwise_conv.bias"))
            {
                graph.bias(&dw, &format!("{name}.depthwise_conv.bias"), d);
            }
            if let Some(ref mut c) = gpu_cache {
                c.layers[layer].conv = graph.slice(&past, t * d, (m.cfg.kernel - 1) * d)?;
            }
            let norm = graph.norm(&format!("{name}.batch_norm"), &dw, d)?;
            let act = graph.activation(&norm, 0)?;
            x = graph.add(
                &x,
                &graph.linear(&format!("{name}.pointwise_conv2"), &act)?,
                1.,
            )?;
            let n = graph.norm(&format!("{base}.norm_feed_forward2"), &x, d)?;
            x = graph.add(&x, &graph.ff(&format!("{base}.feed_forward2"), &n)?, 0.5)?;
            x = graph.norm(&format!("{base}.norm_out"), &x, d)?;
        }
        if let Some(c) = gpu_cache {
            c.filled = (c.filled + t).min(m.cfg.left);
        }
        let cat = self.allocate(t * (d + m.cfg.prompts), true)?;
        graph.kernel(
            "prompt",
            &[&x, &cat],
            Params {
                n: cat.len as u32,
                d: d as u32,
                prompt: prompt as u32,
                prompts: m.cfg.prompts as u32,
                ..Params::default()
            },
            false,
        );
        let h = graph.linear("prompt_kernel.0", &cat)?;
        let h = graph.activation(&h, 1)?;
        let y = graph.linear("prompt_kernel.2", &h)?;
        let y = graph.linear("joint.enc", &y)?;
        graph.end_compute();
        let output = self.allocate(y.len, false)?;
        let blit = msg!(command.0,"blitCommandEncoder"=>Id);
        msg!(blit,"copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:"=>(),y.id()=>Id,0usize=>usize,output.id()=>Id,0usize=>usize,y.len*4=>usize);
        msg!(blit,"endEncoding"=>());
        msg!(command.0,"commit"=>());
        msg!(command.0,"waitUntilCompleted"=>());
        if msg!(command.0,"status"=>usize) == 5 {
            return Err(format!(
                "Metal command failed: {}",
                objc::description(msg!(command.0,"error"=>Id))
            )
            .into());
        }
        let ptr = msg!(output.id(),"contents"=>*const f32);
        Ok(unsafe { std::slice::from_raw_parts(ptr, output.len) }.to_vec())
    }
    fn new_cache(&self, m: &Model) -> Result<MetalCache> {
        let mut layers = Vec::new();
        for _ in 0..m.cfg.layers {
            layers.push(GpuLayer {
                k: self.upload(&vec![0.; m.cfg.left * m.cfg.d], false)?,
                v: self.upload(&vec![0.; m.cfg.left * m.cfg.d], false)?,
                conv: self.upload(&vec![0.; (m.cfg.kernel - 1) * m.cfg.d], false)?,
                pos: None,
            });
        }
        Ok(MetalCache { layers, filled: 0 })
    }
}
struct Graph<'a> {
    metal: &'a Metal,
    command: Id,
    encoder: Cell<Id>,
}
impl Graph<'_> {
    fn compute_encoder(&self) -> Id {
        let id = self.encoder.get();
        if !id.is_null() {
            return id;
        }
        let id = msg!(self.command,"computeCommandEncoder"=>Id);
        self.encoder.set(id);
        id
    }
    fn end_compute(&self) {
        let id = self.encoder.replace(ptr::null_mut());
        if !id.is_null() {
            msg!(id,"endEncoding"=>());
        }
    }
    fn kernel(&self, name: &str, buffers: &[&Buffer], p: Params, grouped: bool) {
        let encoder = self.compute_encoder();
        msg!(encoder,"setComputePipelineState:"=>(),self.metal.pipelines[name].0=>Id);
        for (i, b) in buffers.iter().enumerate() {
            msg!(encoder,"setBuffer:offset:atIndex:"=>(),b.id()=>Id,0usize=>usize,i=>usize);
        }
        msg!(encoder,"setBytes:length:atIndex:"=>(),&p as *const Params=>*const Params,std::mem::size_of::<Params>()=>usize,buffers.len()=>usize);
        let threads = 256;
        let groups = if grouped {
            p.t as usize
        } else {
            (p.n as usize).div_ceil(threads)
        };
        msg!(encoder,"dispatchThreadgroups:threadsPerThreadgroup:"=>(),Size{width:groups,height:1,depth:1}=>Size,Size{width:threads,height:1,depth:1}=>Size);
    }
    fn matrix(&self, b: &Buffer, rows: usize, cols: usize) -> Object {
        let descriptor = msg!(objc::class("MPSMatrixDescriptor"),"matrixDescriptorWithRows:columns:rowBytes:dataType:"=>Id,rows=>usize,cols=>usize,cols*4=>usize,0x10000020u32=>u32);
        Object::owned(
            msg!(msg!(objc::class("MPSMatrix"),"alloc"=>Id),"initWithBuffer:descriptor:"=>Id,b.id()=>Id,descriptor=>Id),
        )
    }
    fn linear(&self, name: &str, x: &Buffer) -> Result<Buffer> {
        let wt = &self.metal.weights[&format!("{name}.weight")];
        let input = if wt.dims.len() == 4 {
            wt.dims[2]
        } else {
            wt.dims[0]
        };
        let output = wt.buffer.len / input;
        let t = x.len / input;
        let y = self.metal.allocate(t * output, true)?;
        if t <= 16 {
            let pipeline = &self.metal.pipelines["matvec"];
            let width = msg!(pipeline.0,"threadExecutionWidth"=>usize);
            let p = Params {
                d: input as u32,
                f: output as u32,
                mode: wt.q8.is_some() as u32,
                ..Params::default()
            };
            let encoder = self.compute_encoder();
            msg!(encoder,"setComputePipelineState:"=>(),pipeline.0=>Id);
            let buffers = [x, wt.q8.as_ref().unwrap_or(&wt.buffer), &y];
            for (i, b) in buffers.iter().enumerate() {
                msg!(encoder,"setBuffer:offset:atIndex:"=>(),b.id()=>Id,0usize=>usize,i=>usize);
            }
            msg!(encoder,"setBytes:length:atIndex:"=>(),&p as *const Params=>*const Params,std::mem::size_of::<Params>()=>usize,3usize=>usize);
            msg!(encoder,"dispatchThreadgroups:threadsPerThreadgroup:"=>(),Size{width:output.div_ceil(256/width),height:t,depth:1}=>Size,Size{width:256,height:1,depth:1}=>Size);
        } else {
            self.end_compute();
            let a = self.matrix(x, t, input);
            let b = self.matrix(&wt.buffer, output, input);
            let c = self.matrix(&y, t, output);
            let kernel = Object::owned(
                msg!(msg!(objc::class("MPSMatrixMultiplication"),"alloc"=>Id),"initWithDevice:transposeLeft:transposeRight:resultRows:resultColumns:interiorColumns:alpha:beta:"=>Id,self.metal.device.0=>Id,0i8=>i8,1i8=>i8,t=>usize,output=>usize,input=>usize,1f64=>f64,0f64=>f64),
            );
            msg!(kernel.0,"encodeToCommandBuffer:leftMatrix:rightMatrix:resultMatrix:"=>(),self.command=>Id,a.0=>Id,b.0=>Id,c.0=>Id);
        }
        let bias = format!("{name}.bias");
        if self.metal.weights.contains_key(&bias) {
            self.bias(&y, &bias, output);
        }
        Ok(y)
    }
    fn bias(&self, x: &Buffer, name: &str, d: usize) {
        self.kernel(
            "bias",
            &[x, self.metal.weight(name)],
            Params {
                n: x.len as u32,
                d: d as u32,
                ..Params::default()
            },
            false,
        );
    }
    fn activation(&self, x: &Buffer, mode: u32) -> Result<Buffer> {
        let y = self.metal.allocate(x.len, true)?;
        self.kernel(
            "unary",
            &[x, &y],
            Params {
                n: x.len as u32,
                mode,
                ..Params::default()
            },
            false,
        );
        Ok(y)
    }
    fn add(&self, x: &Buffer, y: &Buffer, scale: f32) -> Result<Buffer> {
        let z = self.metal.allocate(x.len, true)?;
        self.kernel(
            "residual",
            &[x, y, &z],
            Params {
                n: x.len as u32,
                scale,
                ..Params::default()
            },
            false,
        );
        Ok(z)
    }
    fn norm(&self, name: &str, x: &Buffer, d: usize) -> Result<Buffer> {
        let y = self.metal.allocate(x.len, true)?;
        self.kernel(
            "layernorm",
            &[
                x,
                self.metal.weight(&format!("{name}.weight")),
                self.metal.weight(&format!("{name}.bias")),
                &y,
            ],
            Params {
                d: d as u32,
                t: (x.len / d) as u32,
                ..Params::default()
            },
            true,
        );
        Ok(y)
    }
    fn ff(&self, name: &str, x: &Buffer) -> Result<Buffer> {
        let h = self.linear(&format!("{name}.linear1"), x)?;
        let h = self.activation(&h, 0)?;
        self.linear(&format!("{name}.linear2"), &h)
    }
    fn cat(&self, a: &Buffer, b: &Buffer) -> Result<Buffer> {
        let y = self.metal.allocate(a.len + b.len, true)?;
        self.kernel(
            "concatenate",
            &[a, b, &y],
            Params {
                n: y.len as u32,
                left: a.len as u32,
                ..Params::default()
            },
            false,
        );
        Ok(y)
    }
    fn slice(&self, x: &Buffer, start: usize, n: usize) -> Result<Buffer> {
        let y = self.metal.allocate(n, true)?;
        self.kernel(
            "copy_slice",
            &[x, &y],
            Params {
                n: n as u32,
                left: start as u32,
                ..Params::default()
            },
            false,
        );
        Ok(y)
    }
    fn subsample(&mut self, m: &Model, mel: &Buffer) -> Result<Buffer> {
        let mut t = mel.len / m.fe.mels;
        let mut f = m.fe.mels;
        let mut channels = 1;
        let mut image = None;
        for (layer, dw) in [(0, false), (2, true), (5, true)] {
            let x = image.as_ref().unwrap_or(mel);
            let out_t = t / 2 + 1;
            let out_f = f / 2 + 1;
            let c = 256;
            let y = self.metal.allocate(out_t * out_f * c, true)?;
            let name = format!("encoder.pre_encode.conv.{layer}");
            self.kernel(
                "conv2d",
                &[
                    x,
                    self.metal.weight(&format!("{name}.weight")),
                    self.metal.weight(&format!("{name}.bias")),
                    &y,
                ],
                Params {
                    n: y.len as u32,
                    d: c as u32,
                    t: t as u32,
                    f: f as u32,
                    c: channels as u32,
                    mode: dw as u32,
                    ..Params::default()
                },
                false,
            );
            t = out_t;
            f = out_f;
            channels = c;
            let y = if dw {
                self.linear(&format!("encoder.pre_encode.conv.{}", layer + 1), &y)?
            } else {
                y
            };
            image = Some(self.activation(&y, 1)?);
        }
        let x = image.unwrap();
        let flat = self.metal.allocate(x.len, true)?;
        self.kernel(
            "flatten",
            &[&x, &flat],
            Params {
                n: x.len as u32,
                f: f as u32,
                c: channels as u32,
                ..Params::default()
            },
            false,
        );
        self.linear("encoder.pre_encode.out", &flat)
    }
}

#[test]
fn device_selection_checks_the_requested_gpu_and_preserves_indices() -> Result<()> {
    let devices = vec!["dedicated", "integrated"];
    let integrated_only = |d: &&str| *d == "integrated";
    assert_eq!(
        select_device(devices.clone(), None, integrated_only)?,
        (1, "integrated")
    );
    assert_eq!(
        select_device(devices.clone(), Some(1), integrated_only)?,
        (1, "integrated")
    );
    assert!(select_device(devices.clone(), Some(0), integrated_only).is_err());
    assert!(select_device(devices.clone(), Some(2), |_| true).is_err());
    assert!(select_device(devices.clone(), None, |_| false).is_err());
    assert_eq!(select_device(devices, None, |_| true)?, (0, "dedicated"));
    Ok(())
}
