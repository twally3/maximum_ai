// Qwen3-VL image tower, DeepStack mergers and grouped-query language decoder.
use crate::{
    gpu::{self, Tensor, bf, fp},
    image::Image,
    tokenizer::Prompt,
    weights::Weights,
};

fn layer(w: &Weights, x: &Tensor, key: &str) -> Tensor {
    x.layer(
        w.get(&format!("{key}.weight")),
        w.get(&format!("{key}.bias")),
    )
}
fn merge(w: &Weights, x: &Tensor, deep: Option<usize>) -> Tensor {
    let name = match deep {
        Some(i) => format!("model.visual.deepstack_merger_list.{i}"),
        None => "model.visual.merger".to_owned(),
    };
    let input = if deep.is_some() {
        x.view(4608)
    } else {
        x.clone()
    };
    let z = layer(w, &input, &format!("{name}.norm")).view(4608);
    let z = w.linear(&z, &format!("{name}.linear_fc1")).gelu();
    w.linear(&z, &format!("{name}.linear_fc2"))
}

fn vision(w: &Weights, img: &Image) -> Vec<Tensor> {
    let (width, height) = img.grid();
    // Patches are consecutive within a 2x2 group, then groups are raster ordered.
    let coords: Vec<_> = (0..width * height)
        .map(|i| {
            let group = i / 4;
            (
                group / (width / 2) * 2 + i / 2 % 2,
                group % (width / 2) * 2 + i % 2,
            )
        })
        .collect();
    let n = coords.len();
    let patches = Tensor::upload(n, 1536, |s| {
        for (row, &(y, x)) in s.as_chunks_mut::<1536>().0.iter_mut().zip(&coords) {
            for c in 0..3 {
                for i in 0..256 {
                    let offset = ((16 * y + i / 16) * img.w + 16 * x + i % 16) * 4;
                    let rgb = img.pixels[offset + c] as f32 + 255. - img.pixels[offset + 3] as f32;
                    let value = bf(rgb / 127.5 - 1.);
                    row[c * 512 + i] = value;
                    row[c * 512 + i + 256] = value;
                }
            }
        }
    });
    let table = w.get("model.visual.pos_embed.weight").read();
    let pos = Tensor::upload(n, 1152, |s| {
        for (row, &(y, x)) in s.as_chunks_mut::<1152>().0.iter_mut().zip(&coords) {
            let y = y as f32 * 47. / (height - 1) as f32;
            let x = x as f32 * 47. / (width - 1) as f32;
            let (a, b) = (y.fract(), x.fract());
            for (c, out) in row.iter_mut().enumerate() {
                let at = |dy: usize, dx: usize| {
                    fp(table
                        [((y as usize + dy).min(47) * 48 + (x as usize + dx).min(47)) * 1152 + c])
                };
                *out = bf((1. - a) * ((1. - b) * at(0, 0) + b * at(0, 1))
                    + a * ((1. - b) * at(1, 0) + b * at(1, 1)));
            }
        }
    });
    let mut x = w
        .linear(&patches, "model.visual.patch_embed.proj")
        .add(&pos);
    let cs = Tensor::phases(n, 72, |i, j| {
        let (y, x) = coords[i];
        (if j < 18 { y } else { x }) as f32 * 10000f32.powf(-((j % 18) as f32) / 18.)
    });
    let mut outputs = vec![];
    for i in 0..27 {
        let name = format!("model.visual.blocks.{i}");
        let z = layer(w, &x, &format!("{name}.norm1"));
        let [q, k, v] = w.linear(&z, &format!("{name}.attn.qkv")).split3();
        let z = q.rope(&cs, false).dense(&k.rope(&cs, false), &v, 72);
        x = x.add(&w.linear(&z, &format!("{name}.attn.proj")));
        let z = layer(w, &x, &format!("{name}.norm2"));
        let z = w.linear(&z, &format!("{name}.mlp.linear_fc1")).gelu();
        x = x.add(&w.linear(&z, &format!("{name}.mlp.linear_fc2")));
        if matches!(i, 8 | 16 | 24) {
            outputs.push(merge(w, &x, Some(outputs.len())))
        }
        if i % 4 == 3 {
            gpu::submit()
        }
    }
    outputs.push(merge(w, &x, None));
    outputs
}

pub fn encode(w: &Weights, p: &Prompt, images: &[Image]) -> Tensor {
    let n = p.ids.len();
    let mut x = w.embeddings("model.language_model.embed_tokens.weight", &p.ids);
    let mut coords = Vec::with_capacity(n);
    let mut position = 0;
    let mut features = vec![];
    for (span, img) in p.spans.iter().zip(images) {
        let mut f = vision(w, img);
        f.pop().unwrap().copy_to(0, &x, span.start, span.len());
        features.push(f);
        while coords.len() < span.start {
            coords.push([position; 3]);
            position += 1;
        }
        let (width, height) = (img.w / 32, img.h / 32);
        for j in 0..span.len() {
            coords.push([position, position + j / width, position + j % width]);
        }
        position += width.max(height);
    }
    while coords.len() < n {
        coords.push([position; 3]);
        position += 1;
    }
    let cs = Tensor::phases(n, 128, |i, j| {
        let axis = if j < 60 { j % 3 } else { 0 };
        coords[i][axis] as f32 * 5_000_000f32.powf(-(j as f32) / 64.)
    });
    let limits = Tensor::limits(&(1..=n).collect::<Vec<_>>());
    for i in 0..36 {
        let name = format!("model.language_model.layers.{i}");
        let norm = |x: &Tensor, key: &str| x.rms(w.get(&format!("{name}.{key}.weight")));
        let project = |x: &Tensor, key: &str| w.linear(x, &format!("{name}.{key}"));
        let z = norm(&x, "input_layernorm");
        let qk = |part: &str| {
            let y = project(&z, &format!("self_attn.{part}_proj"));
            y.norm_rope(
                w.get(&format!("{name}.self_attn.{part}_norm.weight")),
                &cs,
                false,
            )
        };
        let a = qk("q").attend(&qk("k"), &project(&z, "self_attn.v_proj"), &limits, 128);
        x = x.add(&project(&a, "self_attn.o_proj"));
        let z = norm(&x, "post_attention_layernorm");
        let z = project(&z, "mlp.gate_proj").swiglu(&project(&z, "mlp.up_proj"));
        x = x.add(&project(&z, "mlp.down_proj"));
        if i < 3 {
            for (span, f) in p.spans.iter().zip(&features) {
                let region = Tensor::new(span.len(), 4096);
                x.copy_to(span.start, &region, 0, span.len());
                region.add(&f[i]).copy_to(0, &x, span.start, span.len());
            }
        }
        if i % 4 == 3 {
            gpu::submit()
        }
    }
    // The diffusion model consumes the pre-final-RMSNorm activations.
    let out = Tensor::new(n - p.drop, 4096);
    x.copy_to(p.drop, &out, 0, out.n);
    out
}
