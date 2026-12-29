use crate::{
    gpu::{self, Tensor, bf, fp},
    image::Image,
    weights::Weights,
};
use native::{Result, json};

pub struct Vae {
    w: Weights,
    mean: Vec<f32>,
    std: Vec<f32>,
}
impl Vae {
    pub fn open(snapshot: &checkpoints::Snapshot) -> Result<Self> {
        let cfg = json::read(snapshot.path().join("vae/config.json"))?;
        let get = |k| -> Result<Vec<f32>> {
            cfg.get(k)?
                .array()?
                .iter()
                .map(|v| Ok(fp(bf(v.f64()? as f32))))
                .collect()
        };
        Ok(Self {
            w: Weights::open(snapshot, "vae")?,
            mean: get("latents_mean")?,
            std: get("latents_std")?,
        })
    }
    fn conv(&self, x: &Tensor, width: usize, key: &str, stride: usize) -> Tensor {
        let weight = format!("{key}.weight");
        let w = self.w.get(&weight);
        let b = self.w.get(&format!("{key}.bias"));
        let shape = self.w.shape(&weight);
        assert_eq!(shape.len(), 4);
        assert_eq!(shape[1], x.d);
        assert_eq!(b.n * b.d, w.n);
        assert_eq!(shape[2], shape[3]);
        if shape[2] == 1 {
            return x.linear(w, Some(b));
        }
        let out = Tensor::new(x.n / (stride * stride), w.n);
        gpu::graph(
            1,
            &[x, w, b, &out],
            [x.n / width, width, x.d, w.n, shape[2], stride],
        );
        out
    }
    fn norm(&self, x: &Tensor, k: &str, activate: bool) -> Tensor {
        x.vae_norm(self.w.get(&format!("{k}.gamma")), activate)
    }
    fn residual(&self, x: &Tensor, width: usize, k: &str) -> Tensor {
        let norm = |x: &Tensor, i| self.norm(x, &format!("{k}.norm{i}"), true);
        let conv = |x: &Tensor, i| self.conv(x, width, &format!("{k}.conv{i}"), 1);
        let z = conv(&norm(x, 1), 1);
        let z = conv(&norm(&z, 2), 2);
        if z.d != x.d {
            z.add(&self.conv(x, width, &format!("{k}.conv_shortcut"), 1))
        } else {
            z.add(x)
        }
    }
    fn middle(&self, x: &Tensor, width: usize, key: &str) -> Tensor {
        let x = self.residual(x, width, &format!("{key}.mid_block.resnets.0"));
        let name = format!("{key}.mid_block.attentions.0");
        let z = self.norm(&x, &format!("{name}.norm"), false);
        let [q, k, v] = self.conv(&z, width, &format!("{name}.to_qkv"), 1).split3();
        let a = q.like();
        gpu::graph(2, &[&q, &k, &v, &a], [x.n, x.d, 0, 0, 0, 0]);
        let x = x.add(&self.conv(&a, width, &format!("{name}.proj"), 1));
        self.residual(&x, width, &format!("{key}.mid_block.resnets.1"))
    }
    fn output(&self, x: &Tensor, width: usize, key: &str) -> Tensor {
        let z = self.norm(x, &format!("{key}.norm_out"), true);
        self.conv(&z, width, &format!("{key}.conv_out"), 1)
    }
    pub fn encode(&self, img: &Image) -> Tensor {
        let mut width = img.w;
        let mut x = self.conv(&img.rgba(), width, "encoder.conv_in", 1);
        for i in 0..5 {
            let name = format!("encoder.down_blocks.{i}");
            let skip = x.clone();
            for j in 0..2 {
                x = self.residual(&x, width, &format!("{name}.resnets.{j}"));
            }
            if i < 4 {
                x = self.conv(&x, width, &format!("{name}.downsampler.resample.1"), 2);
                width /= 2;
                x = x.add(&resample(
                    &skip,
                    width,
                    x.d,
                    if i == 0 { 1 } else { 2 },
                    false,
                ));
            } else {
                x = x.add(&skip);
            }
            gpu::trim();
        }
        let x = self.middle(&x, width, "encoder");
        let x = self.output(&x, width, "encoder");
        let z = self.conv(&x, width, "quant_conv", 1).read();
        Tensor::upload(x.n, 64, |s| {
            for (row, params) in s
                .as_chunks_mut::<64>()
                .0
                .iter_mut()
                .zip(z.as_chunks::<128>().0.iter())
            {
                for c in 0..64 {
                    row[c] = bf((fp(params[c]) - self.mean[c]) / self.std[c]);
                }
            }
        })
    }
    pub fn decode(&self, latents: &Tensor, mut width: usize) -> Tensor {
        let mut pixels = latents.read();
        for (i, x) in pixels.iter_mut().enumerate() {
            *x = bf(fp(*x) * self.std[i % 64] + self.mean[i % 64]);
        }
        let x = self.conv(&Tensor::from(&pixels, 64), width, "post_quant_conv", 1);
        let x = self.conv(&x, width, "decoder.conv_in", 1);
        let mut x = self.middle(&x, width, "decoder");
        for i in 0..5 {
            let name = format!("decoder.up_blocks.{i}");
            let skip = x.clone();
            for j in 0..3 {
                x = self.residual(&x, width, &format!("{name}.resnets.{j}"));
                if x.n * x.d > 100_000_000 {
                    gpu::wait()
                }
            }
            if i < 4 {
                width *= 2;
                let up = resample(&x, width, x.d, 1, true);
                x = self.conv(&up, width, &format!("{name}.upsampler.resample.1"), 1);
                x = x.add(&resample(
                    &skip,
                    width,
                    x.d,
                    if i < 3 { 2 } else { 1 },
                    true,
                ));
            }
            gpu::trim();
        }
        self.output(&x, width, "decoder")
    }
}
fn resample(x: &Tensor, width: usize, d: usize, temporal: usize, up: bool) -> Tensor {
    let y = Tensor::new(if up { x.n * 4 } else { x.n / 4 }, d);
    let len = y.n * d;
    gpu::map(
        "resample",
        &[x, &y],
        &[len, width, d, x.d, temporal, up as usize],
        len,
    );
    y
}

#[test]
#[ignore = "requires Metal and local Turbo weights"]
fn full_resolution() {
    let _device = gpu::init().unwrap();
    let vae = Vae::open(crate::releases::cached("turbo")).unwrap();
    let w = 2752 / 16;
    let h = 1536 / 16;
    let latent = Tensor::upload(w * h, 64, |s| s.fill(0));
    let y = vae.decode(&latent, w);
    assert_eq!((y.n, y.d), (2752 * 1536, 4));
    assert!(y.read().iter().all(|&x| fp(x).is_finite()));
}
