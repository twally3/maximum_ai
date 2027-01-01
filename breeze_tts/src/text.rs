//! T5Gemma2 encoder. Each prompt segment gets independent positions and attention.
use native::{Result, tensor::gemm_cpu};
use qwen3_tts::{
    Weights,
    nn::{self, Matrix},
};
const WIDTH: usize = 1152;
const HEAD: usize = 256;
const QUERY: usize = 4 * HEAD;

fn norm(w: &Weights, name: &str, x: &Matrix) -> Result<Matrix> {
    let scale = w
        .get(&format!("{name}.weight"))?
        .data()
        .iter()
        .map(|v| 1. + v)
        .collect::<Vec<_>>();
    nn::rms_norm(x, &scale, 1e-6)
}

fn rotate(values: &mut [f32], width: usize, scale: &[f32], full: bool) {
    let theta: f32 = if full { 1e6 } else { 1e4 };
    let freq: Vec<_> = (0..HEAD / 2)
        .map(|i| theta.powf(-(i as f32) / 128.) / if full { 8. } else { 1. })
        .collect();
    for (pos, row) in values.chunks_exact_mut(width).enumerate() {
        for head in row.as_chunks_mut::<HEAD>().0 {
            let inv = (head.iter().map(|v| v * v).sum::<f32>() / HEAD as f32 + 1e-6)
                .sqrt()
                .recip();
            for i in 0..HEAD / 2 {
                let j = i + HEAD / 2;
                let (sin, cos) = (pos as f32 * freq[i]).sin_cos();
                let a = head[i] * inv * (1. + scale[i]);
                let b = head[j] * inv * (1. + scale[j]);
                head[i] = a * cos - b * sin;
                head[j] = b * cos + a * sin;
            }
        }
    }
}
fn attention(q: &[f32], k: &[f32], v: &[f32], n: usize, full: bool) -> Vec<f32> {
    let mut result = vec![0.; n * QUERY];
    let mut scores = vec![0.; n * n];
    for h in 0..4 {
        let offset = h * HEAD;
        gemm_cpu(
            &q[offset..],
            k,
            &mut scores,
            n,
            n,
            HEAD,
            true,
            QUERY,
            HEAD,
            n,
            0.,
        );
        for (i, row) in scores.chunks_exact_mut(n).enumerate() {
            let (start, end) = if full {
                (0, n)
            } else {
                (i.saturating_sub(255), (i + 257).min(n))
            };
            row[..start].fill(0.);
            row[end..].fill(0.);
            for x in &mut row[start..end] {
                *x /= 16.;
            }
            nn::softmax(&mut row[start..end]);
        }
        gemm_cpu(
            &scores,
            v,
            &mut result[offset..],
            n,
            HEAD,
            n,
            false,
            n,
            HEAD,
            QUERY,
            0.,
        );
    }
    result
}

pub(crate) fn encode(w: &Weights, ids: &[usize], metal: bool) -> Result<Matrix> {
    let n = ids.len();
    let emb = w.get("text_encoder.embed_tokens.weight")?;
    let mut data = Vec::with_capacity(n * WIDTH);
    for &id in ids {
        if id == 256000 {
            data.extend_from_slice(w.get("text_encoder.embed_tokens.eoi_embedding")?.data());
        } else {
            data.extend(emb.row(id)?.into_iter().map(|x| x * (WIDTH as f32).sqrt()));
        }
    }
    let mut hidden = Matrix::new(n, WIDTH, data)?.on_device(metal);
    for layer in 0..26 {
        let base = format!("text_encoder.layers.{layer}");
        let full = (layer + 1) % 6 == 0;
        let x = norm(w, &format!("{base}.pre_self_attn_layernorm"), &hidden)?;
        let project = |name: &str| nn::project(w, &format!("{base}.self_attn.{name}_proj"), &x);
        let (q, k, v) = (project("q")?, project("k")?, project("v")?);
        let (mut q, mut k) = (q.into_values(), k.into_values());
        rotate(
            &mut q,
            QUERY,
            w.get(&format!("{base}.self_attn.q_norm.weight"))?.data(),
            full,
        );
        rotate(
            &mut k,
            HEAD,
            w.get(&format!("{base}.self_attn.k_norm.weight"))?.data(),
            full,
        );
        let context =
            Matrix::new(n, QUERY, attention(&q, &k, &v.into_values(), n, full))?.on_device(metal);
        let y = nn::project(w, &format!("{base}.self_attn.o_proj"), &context)?;
        hidden.add(&norm(w, &format!("{base}.post_self_attn_layernorm"), &y)?)?;
        let x = norm(w, &format!("{base}.pre_feedforward_layernorm"), &hidden)?;
        let gate = nn::project(w, &format!("{base}.mlp.gate_proj"), &x)?;
        let up = nn::project(w, &format!("{base}.mlp.up_proj"), &x)?;
        let mut gate = gate.into_values();
        for (a, b) in gate.iter_mut().zip(up.into_values()) {
            let t = *a;
            *a = 0.5 * t * (1. + (0.7978846 * (t + 0.044715 * t * t * t)).tanh()) * b;
        }
        let y = nn::project(
            w,
            &format!("{base}.mlp.down_proj"),
            &Matrix::new(n, 6912, gate)?.on_device(metal),
        )?;
        hidden.add(&norm(w, &format!("{base}.post_feedforward_layernorm"), &y)?)?;
    }
    nn::project(
        w,
        "text_encoder_proj",
        &norm(w, "text_encoder.norm", &hidden)?,
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bidirectional_and_local_boundaries() {
        let n = 258;
        let mut v = vec![0.; n * HEAD];
        v[256 * HEAD] = 1.;
        v[257 * HEAD] = 100.;
        v[1] = 1.;
        let q = vec![0.; n * QUERY];
        let k = vec![0.; n * HEAD];
        let out = attention(&q, &k, &v, n, false);
        assert!((out[0] - 1. / 257.).abs() < 1e-6);
        assert_eq!(out[256 * QUERY + 1], 0.);
        assert!(out[255 * QUERY + 1] > 0.);
        assert!((attention(&q, &k, &v, n, true)[0] - 101. / 258.).abs() < 1e-6);
    }
}
