//! Presets for the pinned, split BF16 adapters in releases.rs.
use crate::{
    Preset, Spec,
    gpu::{self, Tensor, fp},
    math::Linear,
    weights::Weights,
};
use std::path::Path;

// Apply BF16 factors separately so the packed base never needs re-quantizing.
pub struct Delta {
    down: Tensor,
    up: Tensor,
    scale: f32,
}
impl Delta {
    pub fn apply(&self, x: &Tensor, out: &Tensor) {
        #[cfg(test)]
        let _timer = gpu::profile::section("LoRA updates");
        let update = x.linear(&self.down, None).linear(&self.up, None);
        assert_eq!((update.n, update.d), (out.n, out.d));
        let len = out.n * out.d;
        gpu::map(
            "add_lora",
            &[&update, out],
            &[len, self.scale.to_bits() as usize],
            len,
        );
    }
}

pub struct Sampling {
    pub cache_threshold: f64,
    pub video_shift: f32,
    pub heads: Option<Vec<(Linear, Linear)>>,
}

// Each pass covers four of the 32 fine intervals. A single weighted linear
// projection predicts their mean velocity. Video and audio have different clocks.
fn plan(shift: f64, step: usize) -> [f32; 4] {
    let time = |i: usize| {
        let q = 1. - i as f64 / 32.;
        1. - shift * q / (1. + (shift - 1.) * q)
    };
    let start = step * 4;
    let span = time(start + 4) - time(start);
    std::array::from_fn(|i| ((time(start + i + 1) - time(start + i)) / span) as f32)
}

fn fuse(data: &[u16], weights: [f32; 4]) -> Vec<f32> {
    let mut out = vec![0.; data.len() / 4];
    for (row, weight) in data.chunks_exact(out.len()).zip(weights) {
        for (v, &x) in out.iter_mut().zip(row) {
            *v += fp(x) * weight;
        }
    }
    out
}

fn heads(weights: &Weights, key: &str, size: usize, shift: f64) -> Result<Vec<Linear>, String> {
    let w = format!("{key}.weight");
    let b = format!("{key}.bias");
    if !weights.matches_bf16(&w, &[32, size, 5376]) || !weights.matches_bf16(&b, &[32, size]) {
        return Err(format!("Invalid or missing PDD heads for {key}"));
    }
    let matrix = weights.get(&w).read();
    let bias = weights.get(&b).read();
    Ok(matrix
        .chunks_exact(4 * size * 5376)
        .zip(bias.chunks_exact(4 * size))
        .enumerate()
        .map(|(i, (m, b))| {
            let p = plan(shift, i);
            Linear::new(fuse(m, p), fuse(b, p))
        })
        .collect())
}

impl Spec {
    fn per_layer(self) -> bool {
        self.preset == Preset::Turbo8 && self.file.contains("v1.2")
    }

    fn load_factors(
        self,
        base: &mut Weights,
        file: &Weights,
        blocks: std::ops::Range<usize>,
    ) -> Result<(), String> {
        let pdd = self.preset == Preset::Pdd;
        let per_layer = self.per_layer();
        let (down, up, alpha) = if pdd {
            for (name, expected) in [
                ("pdd_num_steps", "32"),
                ("pdd_block_size", "4"),
                ("lora_rank", "64"),
                ("lora_alpha", "64.0"),
            ] {
                if file.metadata.get(name).map(String::as_str) != Some(expected) {
                    return Err(format!("Invalid PDD metadata for {name}"));
                }
            }
            ("lora_down", "lora_up", 64.)
        } else {
            // The original FL2VA v0.1 has no alpha field and uses alpha=8.
            let alpha = match file.metadata.get("alpha") {
                Some(v) => v.parse::<f32>().map_err(|_| "Invalid Turbo alpha")?,
                None if self.file.ends_with("4step_v0.1.safetensors") => 8.,
                None => return Err("Missing Turbo alpha".into()),
            };
            ("lora_A.default.weight", "lora_B.default.weight", alpha)
        };
        let mut add = |key: String, rank: usize| -> Result<(), String> {
            let a = format!("{key}.{down}");
            let b = format!("{key}.{up}");
            let shape = base.shape(&format!("{key}.weight"));
            if shape.len() != 2
                || !file.matches_bf16(&a, &[rank, shape[1]])
                || !file.matches_bf16(&b, &[shape[0], rank])
            {
                return Err(format!("Missing or incompatible LoRA factors for {key}"));
            }
            let alpha = if per_layer {
                file.scalar_bf16(&format!("{key}.alpha"))
                    .ok_or_else(|| format!("Missing alpha for {key}"))?
            } else {
                alpha
            };
            if !alpha.is_finite() || alpha <= 0. {
                return Err(format!("Invalid alpha for {key}"));
            }
            base.deltas.insert(
                key,
                Delta {
                    down: file.get(&a).clone(),
                    up: file.get(&b).clone(),
                    scale: alpha / rank as f32,
                },
            );
            Ok(())
        };
        for i in blocks {
            let block = if i < 50 {
                format!("transformer_blocks.{i}")
            } else {
                format!("token_refiner.refiner_blocks.{}", i - 50)
            };
            for key in [
                "attn.to_q",
                "attn.to_k",
                "attn.to_v",
                "attn.to_out.0",
                "ff.net.0.proj",
                "ff.net.2",
            ] {
                add(format!("{block}.{key}"), if pdd { 64 } else { 128 })?;
            }
            if i < 50 && (pdd || per_layer) {
                add(
                    format!("{block}.adaln_proj.linear"),
                    if pdd { 64 } else { 16 },
                )?;
            }
        }
        if per_layer {
            add("norm_out.linear".into(), 16)?;
        }
        Ok(())
    }

    fn attach(
        self,
        base: &mut Weights,
        file: &Weights,
    ) -> Result<Option<Vec<(Linear, Linear)>>, String> {
        self.load_factors(base, file, 0..52)?;
        let pdd = self.preset == Preset::Pdd;
        let per_layer = self.per_layer();
        let expected = base.deltas.len() * if per_layer { 3 } else { 2 } + if pdd { 4 } else { 0 };
        if file.count("") != expected {
            return Err(format!("Unexpected tensors in {}", self.file));
        }
        if !pdd {
            return Ok(None);
        }
        let video = heads(file, "proj_out", 96, self.video_shift as f64)?;
        let audio = heads(file, "audio_proj_out", 32, 3.)?;
        Ok(Some(video.into_iter().zip(audio).collect()))
    }
}

impl Sampling {
    pub fn load(
        base: &mut Weights,
        adapter: Option<(Spec, &Path)>,
        cache_threshold: f64,
    ) -> Result<Self, String> {
        let mut sampling = Self {
            cache_threshold,
            video_shift: 12.,
            heads: None,
        };
        if let Some((s, path)) = adapter {
            let file = Weights::adapter(path);
            sampling.video_shift = s.video_shift;
            sampling.heads = s.attach(base, &file)?;
            eprintln!(
                "Adapter {} • {} projections • video/audio shifts {}/3",
                s.file,
                base.deltas.len(),
                s.video_shift
            );
        }
        Ok(sampling)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::bf;

    fn projection_input() -> Tensor {
        Tensor::upload(8, 5376, |data| {
            for (i, value) in data.iter_mut().enumerate() {
                *value = bf((i % 37) as f32 / 18. - 1.);
            }
        })
    }

    #[test]
    fn pdd_preserves_fine_intervals() {
        for shift in [3., 12.] {
            let sigma = |i: usize| {
                let q = (32 - i) as f64;
                shift * q / (32. + (shift - 1.) * q)
            };
            for i in 0..8 {
                let weights = plan(shift, i);
                assert!((weights.iter().sum::<f32>() - 1.).abs() < 1e-6);
                let fused = fuse(&[1., 2., 3., 4., 5., 6., 7., 8.].map(bf), weights);
                for (c, x) in fused.into_iter().enumerate() {
                    let integral: f64 = (0..4)
                        .map(|j| {
                            let start = i * 4 + j;
                            (sigma(start) - sigma(start + 1)) * (2 * j + c + 1) as f64
                        })
                        .sum();
                    assert!((x as f64 * (sigma(i * 4) - sigma(i * 4 + 4)) - integral).abs() < 1e-6);
                }
            }
        }
        assert_ne!(plan(3., 7), plan(12., 7));
    }

    #[test]
    #[ignore = "requires Metal"]
    fn low_rank_update() {
        let _pool = crate::Pool::new();
        let _dev = gpu::init();
        let x = Tensor::floats(&[1., 2., 3., -1., 4., 0.], 3);
        let delta = Delta {
            down: Tensor::floats(&[1., -1., 2., 0., 1., 1.], 3),
            up: Tensor::floats(&[1., 2., -1., 1.], 2),
            scale: 0.0625,
        };
        let y = Tensor::floats(&[1., 2., 3., 4.], 2);
        delta.apply(&x, &y);
        assert_eq!(
            y.read(),
            [1. + 15. / 16., 2., 3. + 3. / 16., 4. + 9. / 16.].map(bf)
        );
        gpu::trim();
    }

    #[test]
    #[ignore = "requires Metal and the prepare-checks subset"]
    fn first_block_adapters() -> native::Result<()> {
        use crate::model;
        let _pool = crate::Pool::new();
        let _dev = gpu::init();
        let cache = checkpoints::Cache::workspace(true)?;
        let mut base = Weights::open(&[model::first_block()?]);
        let input = projection_input();
        let key = "transformer_blocks.0.attn.to_q";
        let original = base.linear(&input, key).read();
        for spec in model::check_adapters() {
            let file = Weights::adapter(&model::adapter(&cache, None, spec)?);
            spec.load_factors(&mut base, &file, 0..1)?;
            let (count, scale) = match spec.preset {
                Preset::Turbo4 => (6, 1. / 16.),
                Preset::Turbo8 => (8, 1.),
                Preset::Pdd => (7, 1.),
            };
            assert_eq!(base.deltas.len(), count);
            assert_eq!(base.deltas[key].scale, scale);
            let result = base.linear(&input, key).read();
            assert!(result.iter().all(|&v| fp(v).is_finite()));
            assert_ne!(result, original, "inactive adapter {}", spec.file);
            if spec.preset == Preset::Pdd {
                for (name, size, shift) in [("proj_out", 96, 12.), ("audio_proj_out", 32, 3.)] {
                    let projections = heads(&file, name, size, shift)?;
                    assert_eq!(projections.len(), 8);
                    for projection in projections {
                        let y = projection.apply(&[0.25; 5376]);
                        assert_eq!(y.len(), size);
                        assert!(y.iter().all(|v| v.is_finite()) && y.iter().any(|&v| v != 0.));
                    }
                }
            }
            base.deltas.clear();
            gpu::trim();
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires Metal, both H3 transformers and all eight cached adapters"]
    fn released_adapters() {
        let _pool = crate::Pool::new();
        let _dev = gpu::init();

        for reference in [false, true] {
            let shards = crate::model::transformer(&crate::model::cached(), reference).unwrap();
            for (p, area) in [
                (Preset::Turbo4, 960 * 544),
                (Preset::Turbo8, 960 * 544),
                (Preset::Turbo4, 1344 * 768),
                (Preset::Turbo8, 1344 * 768),
                (Preset::Pdd, 1344 * 768),
            ] {
                let spec = p.select(reference, area);
                if reference && area == 960 * 544 {
                    continue;
                }
                let mut base = Weights::open(&shards);
                let path = crate::model::adapter(
                    &checkpoints::Cache::workspace(true).unwrap(),
                    None,
                    spec,
                )
                .unwrap();
                // Probe the last joint block on each real partition before and
                // after attaching the full adapter, without running diffusion.
                let key = "transformer_blocks.49.attn.to_q";
                let input = projection_input();
                let unadapted = base.linear(&input, key).read();
                let sampling = Sampling::load(&mut base, Some((spec, &path)), 0.).unwrap();
                let adapted = base.linear(&input, key).read();
                assert!(adapted.iter().all(|&v| fp(v).is_finite()));
                assert_ne!(adapted, unadapted, "inactive adapter {}", spec.file);
                crate::report_digest(
                    spec.file,
                    adapted.iter().copied().flat_map(u16::to_le_bytes),
                );
                let native8 = !reference && area == 1344 * 768 && p == Preset::Turbo8;
                let q = &base.deltas[key];
                assert_eq!(
                    q.scale,
                    if native8 || p == Preset::Pdd {
                        1.
                    } else {
                        1. / 16.
                    }
                );
                if native8 {
                    assert_eq!(base.deltas["norm_out.linear"].scale, 1.);
                    assert_eq!(
                        base.deltas["transformer_blocks.0.adaln_proj.linear"].down.n,
                        16
                    );
                }
                if p == Preset::Pdd {
                    let heads = sampling.heads.unwrap();
                    assert_eq!(heads.len(), 8);
                    let mut predictions = Vec::new();
                    for (video, audio) in heads {
                        for (head, size) in [(video, 96), (audio, 32)] {
                            let y = head.apply(&[0.25; 5376]);
                            assert_eq!(y.len(), size);
                            assert!(y.iter().all(|v| v.is_finite()) && y.iter().any(|&v| v != 0.));
                            predictions.extend(y);
                        }
                    }
                    crate::report_digest(
                        &format!("{}.heads", spec.file),
                        predictions.into_iter().flat_map(f32::to_le_bytes),
                    );
                    assert_eq!(base.deltas.len(), 362);
                } else {
                    assert!(sampling.heads.is_none());
                    assert_eq!(base.deltas.len(), if native8 { 363 } else { 312 });
                }
                drop(base);
                gpu::trim();
            }
        }
    }
}
