//! Qwen3 prefix encoding and the 1-D Wan diffusion transformer.
use super::*;

pub(crate) struct Context {
    kv: Vec<(Buf, Buf)>,
    repeat: usize,
}

pub fn sigma(i: usize, steps: usize, shift: f32) -> f32 {
    if i == 0 {
        return 1.;
    }
    let t = (steps - i) as f32 / steps as f32;
    shift * t / (1. + (shift - 1.) * t)
}

pub fn frequencies(rows: usize, theta: f64) -> Vec<f32> {
    let mut v = Vec::with_capacity(rows * 128);
    for i in 0..rows {
        for j in 0..64 {
            let a = i as f64 * theta.powf(-(j as f64) / 64.);
            v.extend([a.cos() as f32, a.sin() as f32]);
        }
    }
    v
}

impl Model {
    pub(crate) fn w(&self, name: &str) -> &Buf {
        &self.weights[name]
    }
    fn mm(&self, x: &Buf, key: &str, k: usize) -> Result<Buf> {
        self.g.mm(x, self.w(&format!("{key}.weight")), k)
    }
    pub(crate) fn linear(&self, x: &Buf, key: &str, k: usize, act: usize) -> Result<Buf> {
        let y = self.mm(x, key, k)?;
        self.g.activate(&y, self.w(&format!("{key}.bias")), act)
    }
    fn rms(&self, x: &Buf, d: usize, key: &str) -> Result<Buf> {
        let w = self.w(&format!("{key}.weight"));
        self.g.norm(x, d, 0, w, w, 0)
    }
    fn encode(&self, ids: &[usize]) -> Result<Buf> {
        let g = &self.g;
        let mut embedding = Vec::with_capacity(ids.len() * TEXT);
        for &id in ids {
            let start = id * TEXT * 2;
            embedding.extend(native::gguf::decode(
                self.embed.0,
                &self.embed.1[start..start + TEXT * 2],
            )?);
        }
        let mut x = g.input(embedding)?;
        let freq = g.input(frequencies(ids.len(), 1e6))?;
        for i in 0..28 {
            let p = format!("text_encoder/model.layers.{i}");
            let a = self.rms(&x, TEXT, &format!("{p}.input_layernorm"))?;
            let proj = |name: &str| self.mm(&a, &format!("{p}.self_attn.{name}_proj"), TEXT);
            let q = self.rms(&proj("q")?, 128, &format!("{p}.self_attn.q_norm"))?;
            let k = self.rms(&proj("k")?, 128, &format!("{p}.self_attn.k_norm"))?;
            let q = g.rope(&q, &freq, 16, true)?;
            let k = g.rope(&k, &freq, 8, true)?;
            let out = g.attention(&q, &k, &proj("v")?, true, 1)?;
            x = g.add(&x, &self.mm(&out, &format!("{p}.self_attn.o_proj"), TEXT)?)?;
            let a = self.rms(&x, TEXT, &format!("{p}.post_attention_layernorm"))?;
            let gate = self.mm(&a, &format!("{p}.mlp.gate_proj"), TEXT)?;
            let up = self.mm(&a, &format!("{p}.mlp.up_proj"), TEXT)?;
            let h = g.activate(&gate, &up, 2)?;
            x = g.add(&x, &self.mm(&h, &format!("{p}.mlp.down_proj"), 6144)?)?;
        }
        self.rms(&x, TEXT, "text_encoder/model.norm")
    }
    pub(crate) fn condition(&self, prompt: &str) -> Result<Context> {
        let ids = self.tok.encode(prompt)?;
        let rows = (ids.len() + 1).min(512);
        self.g.batch(|| {
            // Qwen is causal. All rows after the valid prefix are zeroed before
            // projection. Keep one such row and include its multiplicity in softmax.
            let x = if ids.is_empty() {
                self.g.input(vec![0.; TEXT])?
            } else {
                // Round causal text up to a common matrix size to reuse MPS pipelines.
                let valid = ids.len() * TEXT;
                let mut padded = ids;
                padded.resize(padded.len().next_multiple_of(32), 0);
                let x = self.encode(&padded)?;
                self.g
                    .map(c"pad_context", &[valid], &[&x], rows * TEXT, |v| {
                        v[..valid].copy_from_slice(&x.data[..valid])
                    })?
            };
            self.project_context(&x, 513 - rows)
        })
    }
    fn project_context(&self, x: &Buf, repeat: usize) -> Result<Context> {
        let x = self.linear(x, "dit/text_embedding.0", TEXT, 1)?;
        let x = self.linear(&x, "dit/text_embedding.2", WIDTH, 0)?;
        let mut kv = Vec::new();
        for i in 0..30 {
            let p = format!("dit/blocks.{i}.cross_attn");
            let k = self.linear(&x, &format!("{p}.k"), WIDTH, 0)?;
            let k = self.rms(&k, WIDTH, &format!("{p}.norm_k"))?;
            let v = self.linear(&x, &format!("{p}.v"), WIDTH, 0)?;
            // All keys and values for an empty prompt are identical. Every
            // softmax row sums to one, so project the single value only once.
            let v = if repeat == 512 {
                self.linear(&v, &format!("{p}.o"), WIDTH, 0)?
            } else {
                v
            };
            kv.push((k, v));
        }
        Ok(Context { kv, repeat })
    }
    pub(crate) fn time(&self, t: f32) -> Result<(Buf, Buf)> {
        let mut freq = vec![0.; 256];
        for i in 0..128 {
            let theta = t as f64 * 10000f64.powf(-(i as f64) / 128.);
            freq[i] = theta.cos() as f32;
            freq[i + 128] = theta.sin() as f32;
        }
        let f = self.g.input(freq)?;
        let y = self.linear(&f, "dit/time_embedding.0", 256, 3)?;
        let key = "dit/time_embedding.2";
        let a = self.mm(&y, key, WIDTH)?;
        let b = self.w("dit/time_embedding.2.bias");
        let t = self.g.add(&a, b)?;
        let v = self.g.activate(&a, b, 3)?;
        Ok((t, self.linear(&v, "dit/time_projection.1", WIDTH, 0)?))
    }
    pub(crate) fn predict(
        &self,
        latent: &Buf,
        context: &Context,
        time: &Buf,
        modulation: &Buf,
        freq: &Buf,
    ) -> Result<Buf> {
        let g = &self.g;
        let mut x = self.linear(latent, "dit/patch_embedding", 128, 0)?;
        for (i, (ck, cv)) in context.kv.iter().enumerate() {
            let block = format!("dit/blocks.{i}");
            let m = g.add(modulation, self.w(&format!("{block}.modulation")))?;
            let norm = |a: &Buf, offset| g.norm(a, WIDTH, 2, &m, &m, offset);
            let proj = |a: &Buf, key: &str| self.linear(a, &format!("{block}.{key}"), WIDTH, 0);
            let qk = |a: &Buf, part: &str, which: &str| {
                self.rms(
                    &proj(a, &format!("{part}.{which}"))?,
                    WIDTH,
                    &format!("{block}.{part}.norm_{which}"),
                )
            };
            let residual = |x: &Buf, a: &Buf, key: &str, d: usize, gate: usize| {
                let p = format!("{block}.{key}");
                g.residual(
                    x,
                    &self.mm(a, &p, d)?,
                    self.w(&format!("{p}.bias")),
                    &m,
                    gate * WIDTH,
                )
            };
            let a = norm(&x, 0)?;
            let q = g.rope(&qk(&a, "self_attn", "q")?, freq, 12, false)?;
            let k = g.rope(&qk(&a, "self_attn", "k")?, freq, 12, false)?;
            let v = proj(&a, "self_attn.v")?;
            let y = g.attention(&q, &k, &v, false, 1)?;
            x = residual(&x, &y, "self_attn.o", WIDTH, 2)?;
            if context.repeat == 512 {
                x = g.add(&x, cv)?;
            } else {
                let a = g.norm(
                    &x,
                    WIDTH,
                    1,
                    self.w(&format!("{block}.norm3.weight")),
                    self.w(&format!("{block}.norm3.bias")),
                    0,
                )?;
                let q = qk(&a, "cross_attn", "q")?;
                let y = g.attention(&q, ck, cv, false, context.repeat)?;
                x = residual(&x, &y, "cross_attn.o", WIDTH, 0)?;
            }
            let a = norm(&x, 3 * WIDTH)?;
            let f = self.linear(&a, &format!("{block}.ffn.0"), WIDTH, 1)?;
            x = residual(&x, &f, "ffn.2", 8960, 5)?;
        }
        let m = g.add(self.w("dit/head.modulation"), time)?;
        let a = g.norm(&x, WIDTH, 2, &m, &m, 0)?;
        self.linear(&a, "dit/head.head", WIDTH, 0)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    fn compare(path: &Path, name: &str, a: &[f32]) -> Result<f64> {
        let raw = fs::read(path.join(format!("{name}.bin")))?;
        let b: Vec<_> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| f32::from_le_bytes(*x))
            .collect();
        assert_eq!(raw.len(), a.len() * 4, "{name} shape");
        if name == "noise" {
            assert_eq!(a, b);
        }
        let mut dot = 0.;
        let mut aa = 0.;
        let mut bb = 0.;
        for (&x, &y) in a.iter().zip(&b) {
            dot += x as f64 * y as f64;
            aa += x as f64 * x as f64;
            bb += y as f64 * y as f64;
        }
        let cosine = dot / (aa * bb).sqrt();
        eprintln!(
            "{name} cosine={cosine:.8}, RMS ratio={:.6}",
            (aa / bb).sqrt()
        );
        assert!(cosine.is_finite());
        assert!((0.75..1.25).contains(&(aa / bb).sqrt()));
        Ok(cosine)
    }
    fn transpose(x: &[f32]) -> Vec<f32> {
        let n = x.len() / 128;
        (0..x.len()).map(|j| x[j % n * 128 + j / n]).collect()
    }
    #[test]
    #[ignore = "requires the pinned checkpoint and MOSS_REF PyTorch tensors"]
    fn replay() -> Result<()> {
        let root = PathBuf::from(std::env::var("MOSS_REF")?);
        let m = Model::load(Config {
            bits: std::env::var("BITS").unwrap_or("16".into()).parse()?,
            local_files_only: true,
            ..Default::default()
        })?;
        let prompt =
            "Steady rain pattering on a metal roof with distant rolling thunder. duration: 1.0s";
        let ids = m.tok.encode(prompt)?;
        assert_eq!(
            ids,
            [
                623, 3149, 88, 11174, 281, 30336, 389, 264, 9317, 15134, 448, 28727, 20097, 36843,
                13, 8090, 25, 220, 16, 13, 15, 82
            ]
        );
        let g = &m.g;
        let mut ctx = g.batch(|| m.encode(&ids))?.into_vec();
        ctx.resize(512 * TEXT, 0.);
        assert!(compare(&root, "context", &ctx)? > 0.999);
        let p = m.condition(prompt)?;
        let neg = m.condition("")?;
        let freq = g.input(frequencies(1500, 10000.))?;
        let mut z = random::noise(42, 1500)();
        compare(&root, "noise", &transpose(&z))?;
        for i in 0..2 {
            let s = sigma(i, 2, 5.);
            let (t, a) = g.batch(|| m.time(s * 1000.))?;
            let x = g.input(z.clone())?;
            let run = |ctx: &Context| {
                g.batch(|| m.predict(&x, ctx, &t, &a, &freq))
                    .map(Buf::into_vec)
            };
            let v = run(&p)?;
            let n = run(&neg)?;
            assert!(compare(&root, &format!("v{i}"), &transpose(&v))? > 0.999);
            assert!(compare(&root, &format!("n{i}"), &transpose(&n))? > 0.999);
            for j in 0..z.len() {
                z[j] += (sigma(i + 1, 2, 5.) - s) * (n[j] + 4. * (v[j] - n[j]));
            }
            assert!(compare(&root, &format!("z{i}"), &transpose(&z))? > 0.99);
        }
        let truth = native::gguf::decode(0, &fs::read(root.join("z1.bin"))?)?;
        let a: Vec<_> = (0..truth.len())
            .map(|i| truth[i % 128 * 1500 + i / 128])
            .collect();
        let out = m.decode(&a, 48000)?;
        assert!(compare(&root, "audio", &out)? > 0.99999);
        assert!(compare(&root, "audio", &m.decode(&z, 48000)?)? > 0.97);
        let request = Request {
            prompt: prompt.into(),
            append_duration_suffix: false,
            duration: 1.,
            steps: 2,
            seed: 42,
            ..Default::default()
        };
        assert!(compare(&root, "audio", &m.generate(&request)?)? > 0.97);
        Ok(())
    }
}
