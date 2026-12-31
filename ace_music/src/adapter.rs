//! User-supplied standard linear adapters. A caller-supplied digest pins the
//! exact safetensors file. Scaling is explicit, never read from sidecars.
use crate::gpu::{Buf, Gpu};
use native::{
    Result,
    checkpoint::{Weight, Weights},
    invalid,
};
use std::{collections::HashMap, path::PathBuf};

#[derive(Debug, Clone)]
pub struct Adapter {
    pub file: PathBuf,
    pub sha256: String,
    /// Effective scale, including alpha/rank if the trainer uses it.
    pub scale: f32,
}
pub(crate) struct Pair {
    pub down: Buf,
    pub up: Buf,
    pub rank: usize,
}
fn name(key: &str, dit: bool) -> Result<(String, usize)> {
    let key = key.strip_suffix(".weight").unwrap_or(key);
    let key = key.strip_suffix(".default").unwrap_or(key);
    let (target, part) = key
        .rsplit_once('.')
        .ok_or_else(|| invalid("Missing LoRA component"))?;
    let mut target = target;
    for prefix in [
        "base_model.model.",
        "diffusion_model.",
        "model.language_model.",
        "language_model.model.",
        "model.",
        "transformer.",
    ] {
        target = target.strip_prefix(prefix).unwrap_or(target);
    }
    let index = match part {
        "lora_A" | "lora_down" => 0,
        "lora_B" | "lora_up" => 1,
        _ => return Err(invalid(format!("Unsupported adapter tensor {key}"))),
    };
    Ok((
        format!("{}{target}", if dit { "model.transformer." } else { "" }),
        index,
    ))
}
fn shape(target: &str) -> Result<(usize, usize)> {
    let target = target.strip_prefix("model.transformer.").unwrap_or(target);
    let (layer, op) = target
        .strip_prefix("layers.")
        .and_then(|v| v.split_once('.'))
        .ok_or_else(|| invalid("Invalid adapter layer"))?;
    let i: usize = layer.parse()?;
    if i >= 24 || layer != i.to_string() {
        return Err(invalid("Unknown Flash adapter layer"));
    }
    Ok(match op {
        "mlp.gate_proj" | "mlp.up_proj" => (2048, 6144),
        "mlp.down_proj" => (6144, 2048),
        "linear_attn.in_proj_qkv" if i % 4 != 3 => (2048, 6144),
        "linear_attn.in_proj_z" | "linear_attn.out_proj" if i % 4 != 3 => (2048, 2048),
        "linear_attn.in_proj_a" | "linear_attn.in_proj_b" if i % 4 != 3 => (2048, 16),
        "self_attn.q_proj" if i % 4 == 3 => (2048, 4096),
        "self_attn.k_proj" | "self_attn.v_proj" if i % 4 == 3 => (2048, 512),
        "self_attn.o_proj" if i % 4 == 3 => (2048, 2048),
        _ => {
            return Err(invalid(format!(
                "Unknown Flash adapter projection {target}"
            )));
        }
    })
}
impl Adapter {
    pub(crate) fn load(&self, g: &Gpu, dit: bool) -> Result<HashMap<String, Pair>> {
        let cwd = std::env::current_dir()?;
        let root = cwd
            .ancestors()
            .find(|p| p.join("checkpoints/Cargo.toml").is_file())
            .ok_or_else(|| invalid("Run from maximum_ai"))?
            .join("models");
        let path = self.file.canonicalize()?;
        if !path.starts_with(root)
            || !path.is_file()
            || path.extension().and_then(|e| e.to_str()) != Some("safetensors")
            || !(self.scale > 0. && self.scale <= 2.)
        {
            return Err(invalid(
                "Expected a safetensors adapter under models/ and a scale in (0,2]",
            ));
        }
        if !checkpoints::sha256_file(&path)?.eq_ignore_ascii_case(&self.sha256) {
            return Err(invalid("LoRA SHA-256 mismatch"));
        }
        let weights = Weights::open_files(
            path.parent().unwrap(),
            [path
                .file_name()
                .unwrap()
                .to_str()
                .ok_or_else(|| invalid("Invalid adapter filename"))?],
        )?;
        let mut pairs = HashMap::<String, [Option<Weight>; 2]>::new();
        for key in weights.names() {
            let (target, side) = name(key, dit)?;
            if pairs.entry(target).or_default()[side]
                .replace(weights.tensor(key)?)
                .is_some()
            {
                return Err(invalid("Duplicate LoRA tensor"));
            }
        }
        if pairs.is_empty() {
            return Err(invalid("Empty adapter"));
        }
        let mut loaded = HashMap::new();
        for (target, pair) in pairs {
            let [Some(a), Some(b)] = pair else {
                return Err(invalid("Incomplete LoRA pair"));
            };
            let (k, n) = shape(&target)?;
            let rank = *a
                .shape
                .first()
                .ok_or_else(|| invalid("Invalid LoRA rank"))?;
            if rank == 0 || rank > k || a.shape != [rank, k] || b.shape != [n, rank] {
                return Err(invalid(format!("Wrong LoRA shape for {target}")));
            }
            let down = a.values();
            let up: Vec<_> = b.values().into_iter().map(|v| v * self.scale).collect();
            if !down
                .iter()
                .chain(&up)
                .all(|&v| native::tensor::round_bf16(v).is_finite())
            {
                return Err(invalid("Non-finite LoRA weights"));
            }
            loaded.insert(
                target,
                Pair {
                    down: g.bf(&down)?,
                    up: g.bf(&up)?,
                    rank,
                },
            );
        }
        Ok(loaded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn projection_names_and_dimensions() -> Result<()> {
        let (key, side) = name(
            "base_model.model.model.layers.3.self_attn.q_proj.lora_A.default.weight",
            false,
        )?;
        assert_eq!(key, "layers.3.self_attn.q_proj");
        assert_eq!(side, 0);
        assert_eq!(shape(&key)?, (2048, 4096));
        let (key, side) = name(
            "transformer.layers.0.linear_attn.in_proj_z.lora_up.weight",
            true,
        )?;
        assert_eq!(key, "model.transformer.layers.0.linear_attn.in_proj_z");
        assert_eq!(side, 1);
        assert_eq!(shape(&key)?, (2048, 2048));
        assert!(shape("layers.0.self_attn.q_proj").is_err());
        assert!(shape("layers.24.mlp.up_proj").is_err());
        assert!(name("model.layers.0.mlp.up_proj.weight", false).is_err());
        Ok(())
    }
    #[test]
    #[ignore = "requires Metal"]
    fn rank_one_residual() -> Result<()> {
        let g = Gpu::new()?;
        let mut w = crate::gpu::Params::default();
        w.tensors
            .insert("test.weight".into(), g.bf(&[0.5; 64 * 32])?);
        w.adapters.insert(
            "test".into(),
            Pair {
                down: g.bf(&[0.125; 64])?,
                up: g.bf(&[0.25; 32])?,
                rank: 1,
            },
        );
        let y = w.linear(&g, &g.bf(&[1.; 64])?, 1, 64, 32, "test")?;
        assert_eq!(g.read(&y, 0, 32, false)?, vec![34.; 32]);
        Ok(())
    }
}
