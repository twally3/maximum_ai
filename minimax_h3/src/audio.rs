//! DAC encoder and BigVGAN decoder. Audio stays in float32, including
//! weight normalization, the anti-aliasing filters and periodic activations.
use crate::model::Vae;
use crate::{
    math::{Linear, Stats, matmul},
    weights::Weights,
};

fn add(x: &mut [f32], y: &[f32]) {
    assert_eq!(x.len(), y.len());
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}
fn conv(
    w: &Weights,
    k: &str,
    x: &[f32],
    stride: usize,
    dilation: usize,
    transpose: bool,
) -> Vec<f32> {
    let key = format!("{k}.weight_v");
    let &[a, b, kernel] = w.shape(&key) else {
        panic!("Invalid convolution {k}")
    };
    let mut v = w.floats(&key);
    let g = w.floats(&format!("{k}.weight_g"));
    for (row, g) in v.chunks_exact_mut(b * kernel).zip(g) {
        let scale = g / row.iter().map(|v| v * v).sum::<f32>().sqrt();
        for x in row {
            *x *= scale;
        }
    }
    let (cin, cout) = if transpose { (a, b) } else { (b, a) };
    let key = format!("{k}.bias");
    let bias = if w.has(&key) {
        w.floats(&key)
    } else {
        vec![0.; cout]
    };
    let n = x.len() / cin;
    let pad = if transpose {
        (kernel - stride) / 2
    } else if stride == 1 {
        dilation * (kernel - 1) / 2
    } else {
        stride.div_ceil(2)
    };
    let count = if transpose {
        n * stride
    } else {
        (n + 2 * pad - dilation * (kernel - 1) - 1) / stride + 1
    };
    // Transpose from the checkpoint's OIK (or IOK) to OKI once per call.
    let mut weights = vec![0.; v.len()];
    for o in 0..cout {
        for i in 0..cin {
            let j = if transpose { i * cout + o } else { o * cin + i };
            for t in 0..kernel {
                weights[(o * kernel + t) * cin + i] = v[j * kernel + t];
            }
        }
    }
    let mut y = Vec::with_capacity(count * cout);
    let batch = (2_097_152 / (kernel * cin)).min(count);
    for offset in (0..count).step_by(batch) {
        let len = batch.min(count - offset);
        let mut col = vec![0.; len * kernel * cin];
        for (t, row) in col.chunks_exact_mut(kernel * cin).enumerate() {
            for (j, part) in row.chunks_exact_mut(cin).enumerate() {
                let pos = if transpose {
                    let Some(p) = (t + offset + pad).checked_sub(j) else {
                        continue;
                    };
                    if p % stride != 0 {
                        continue;
                    }
                    p / stride
                } else {
                    ((t + offset) * stride + j * dilation).wrapping_sub(pad)
                };
                if pos < n {
                    part.copy_from_slice(&x[pos * cin..(pos + 1) * cin]);
                }
            }
        }
        let mut z = matmul(&col, &weights, kernel * cin);
        for row in z.chunks_exact_mut(cout) {
            add(row, &bias);
        }
        y.extend(z);
    }
    y
}
fn snake(w: &Weights, k: &str, x: &[f32]) -> Vec<f32> {
    let a = w.floats(&format!("{k}.alpha"));
    x.iter()
        .zip(a.iter().cycle())
        .map(|(&x, &a)| x + (a * x).sin().powi(2) / (a + 1e-9))
        .collect()
}
fn periodic(w: &Weights, k: &str, x: &[f32]) -> Vec<f32> {
    let alpha = w
        .floats(&format!("{k}.act.alpha"))
        .into_iter()
        .map(f32::exp)
        .collect::<Vec<_>>();
    let inv = w
        .floats(&format!("{k}.act.beta"))
        .into_iter()
        .map(|x| 1. / (x.exp() + 1e-9))
        .collect::<Vec<_>>();
    let up = w.floats(&format!("{k}.upsample.filter"));
    let down = w.floats(&format!("{k}.downsample.lowpass.filter"));
    let c = alpha.len();
    let n = x.len() / c;
    let mut z = vec![0.; 2 * x.len()];
    for (i, row) in z.chunks_exact_mut(c).enumerate() {
        for j in ((i + 5) % 2..12).step_by(2) {
            let src = ((i + 5).saturating_sub(j) / 2).min(n - 1) * c;
            for (a, v) in row.iter_mut().zip(&x[src..src + c]) {
                *a += *v * (2. * up[j]);
            }
        }
        for j in 0..c {
            row[j] += (row[j] * alpha[j]).sin().powi(2) * inv[j];
        }
    }
    let mut y = vec![0.; x.len()];
    for (i, row) in y.chunks_exact_mut(c).enumerate() {
        for (j, &filter) in down.iter().enumerate() {
            let src = (i * 2 + j).saturating_sub(5).min(n * 2 - 1) * c;
            for (a, v) in row.iter_mut().zip(&z[src..src + c]) {
                *a += *v * filter;
            }
        }
    }
    y
}
fn synth(w: &Weights, latents: &[f32]) -> Vec<f32> {
    let z = Linear::load(w, "dec_in_proj").apply(latents);
    let mut x = conv(w, "decoder.conv_pre", &z, 1, 1, false);
    for (i, stride) in [5, 5, 2, 2, 2, 2, 2].into_iter().enumerate() {
        x = conv(w, &format!("decoder.ups.{i}.0"), &x, stride, 1, true);
        let mut sum = vec![0.; x.len()];
        for j in 0..3 {
            let name = format!("decoder.resblocks.{}", i * 3 + j);
            let mut y = x.clone();
            for (r, d) in [1, 3, 5].into_iter().enumerate() {
                let mut z = periodic(w, &format!("{name}.activations.{}", 2 * r), &y);
                z = conv(w, &format!("{name}.convs1.{r}"), &z, 1, d, false);
                z = periodic(w, &format!("{name}.activations.{}", 2 * r + 1), &z);
                z = conv(w, &format!("{name}.convs2.{r}"), &z, 1, 1, false);
                add(&mut y, &z);
            }
            add(&mut sum, &y);
        }
        for v in &mut sum {
            *v /= 3.;
        }
        x = sum;
    }
    let z = periodic(w, "decoder.activation_post", &x);
    let mut y = conv(w, "decoder.conv_post", &z, 1, 1, false);
    for v in &mut y {
        assert!(v.is_finite());
        *v = v.clamp(-1., 1.);
    }
    y
}
pub fn decode(dir: &Vae, data: &[f32]) -> Vec<f32> {
    let w = Weights::open(&dir.shards);
    let stats = Stats::load(&dir.config);
    let z: Vec<_> = data
        .iter()
        .enumerate()
        .map(|(i, &v)| stats.restore(v, i % 32))
        .collect();
    let (l, r) = z.split_at(z.len() / 2);
    let (left, right) = std::thread::scope(|scope| {
        let worker = scope.spawn(|| synth(&Weights::open(&dir.shards), r));
        (synth(&w, l), worker.join().unwrap())
    });
    left.into_iter()
        .zip(right)
        .flat_map(|(a, b)| [a, b])
        .collect()
}
fn norm(w: &Weights, k: &str, x: &[f32]) -> Vec<f32> {
    let weight = w.floats(&format!("pre_block.{k}.weight"));
    let bias = w.floats(&format!("pre_block.{k}.bias"));
    let d = weight.len();
    let mut x = x.to_vec();
    for row in x.chunks_exact_mut(d) {
        let mean = row.iter().sum::<f32>() / d as f32;
        let inv = (row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / d as f32 + 1e-5)
            .sqrt()
            .recip();
        for i in 0..d {
            row[i] = (row[i] - mean) * inv * weight[i] + bias[i];
        }
    }
    x
}
fn project(w: &Weights, x: &[f32]) -> Vec<f32> {
    let linear = |k: &str, x: &[f32]| Linear::load(w, &format!("pre_block.{k}")).apply(x);
    let mut out = linear("proj", &norm(w, "norm3", x));
    let mut qkv = matmul(
        &norm(w, "norm1", x),
        &w.floats("pre_block.attn.qkv.weight"),
        2048,
    );
    let q = w.floats("pre_block.attn.q_bias");
    let v = w.floats("pre_block.attn.v_bias");
    for row in qkv.as_chunks_mut::<6144>().0 {
        add(&mut row[..2048], &q);
        add(&mut row[4096..], &v);
    }
    let mut pooled = vec![0.; out.len()];
    for (t, row) in pooled.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        for head in 0..8 {
            let at = |t: usize, i: usize| {
                let start = t * 6144 + i * 2048 + head * 256;
                &qkv[start..start + 256]
            };
            let q = at(t, 0);
            let mut scores: Vec<_> = (0..=t)
                .map(|j| q.iter().zip(at(j, 1)).map(|(a, b)| a * b).sum::<f32>() / 16.)
                .collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for v in &mut scores {
                *v = (*v - max).exp();
            }
            let scale = 1. / (scores.iter().sum::<f32>() * 64.);
            for (j, s) in scores.into_iter().enumerate() {
                for (a, vs) in row.iter_mut().zip(at(j, 2).as_chunks::<8>().0) {
                    *a += s * scale * vs.iter().sum::<f32>();
                }
            }
        }
    }
    add(&mut out, &linear("attn.proj", &pooled));
    let z = norm(w, "mlp.norm", &norm(w, "norm2", &out));
    let mut a = linear("mlp.w0", &z);
    for (v, b) in a.iter_mut().zip(linear("mlp.w1", &z)) {
        let x = *v;
        *v = b * 0.5 * x * (1. + (0.7978846 * x * (1. + 0.044715 * x * x)).tanh());
    }
    add(&mut out, &linear("mlp.w2", &a));
    Linear::load(w, "mean_proj").apply(&out)
}
pub fn encode(dir: &Vae, audio: &[f32]) -> Vec<f32> {
    let w = Weights::open(&dir.shards);
    let stats = Stats::load(&dir.config);
    let mut latents = vec![];
    for channel in 0..2 {
        let mut pcm: Vec<_> = audio.iter().skip(channel).step_by(2).copied().collect();
        pcm.resize(pcm.len().next_multiple_of(800), 0.);
        let mut x = conv(&w, "encoder.block.0", &pcm, 1, 1, false);
        for (i, stride) in [2, 4, 4, 5, 5].into_iter().enumerate() {
            let name = format!("encoder.block.{}.block", i + 1);
            for (j, d) in [1, 3, 9].into_iter().enumerate() {
                let p = format!("{name}.{j}.block");
                let mut z = snake(&w, &format!("{p}.0"), &x);
                z = conv(&w, &format!("{p}.1"), &z, 1, d, false);
                z = snake(&w, &format!("{p}.2"), &z);
                z = conv(&w, &format!("{p}.3"), &z, 1, 1, false);
                add(&mut x, &z);
            }
            x = snake(&w, &format!("{name}.3"), &x);
            x = conv(&w, &format!("{name}.4"), &x, stride, 1, false);
        }
        x = snake(&w, "encoder.block.6", &x);
        x = conv(&w, "encoder.block.7", &x, 1, 1, false);
        latents.extend(
            project(&w, &x)
                .into_iter()
                .enumerate()
                .map(|(i, v)| stats.normalize(v, i % 32)),
        );
    }
    latents
}
#[test]
#[ignore = "requires H3 audio VAE"]
fn tone() {
    let _pool = crate::Pool::new();
    let dir = &crate::model::vae(&crate::model::cached(), "audio_vae").unwrap();
    let x: Vec<_> = (0..16000)
        .flat_map(|i| {
            [440., 660.].map(|hz| (std::f32::consts::TAU * hz * i as f32 / 32000.).sin() * 0.25)
        })
        .collect();
    let z = encode(dir, &x);
    assert_eq!(z.len(), 20 * 64);
    let y = decode(dir, &z);
    assert_eq!(y.len(), x.len());
    for (c, hz) in [440., 660.].into_iter().enumerate() {
        let peak = |hz: f32| {
            (0..2)
                .map(|a| {
                    y.iter()
                        .skip(c)
                        .step_by(2)
                        .enumerate()
                        .map(|(i, v)| {
                            v * (std::f32::consts::TAU * (hz * i as f32 / 32000. + a as f32 / 4.))
                                .sin()
                        })
                        .sum::<f32>()
                        .powi(2)
                })
                .sum::<f32>()
                .sqrt()
                / 8000.
        };
        eprintln!("{hz} Hz magnitude {}", peak(hz));
        assert!(peak(hz) > 0.03 && peak(hz) > peak(1100. - hz) * 3.);
    }
}

#[cfg(h3_cuda)]
#[test]
#[ignore = "requires CUDA and the H3 audio VAE"]
fn benchmark_cuda_audio() {
    let _guard = crate::gpu::init();
    let dir = crate::model::vae(&crate::model::cached(), "audio_vae").unwrap();
    let mut rng = crate::math::Noise(42);
    let data: Vec<_> = (0..207 * 64).map(|_| rng.normal()).collect();
    let start = std::time::Instant::now();
    let samples = decode(&dir, &data);
    eprintln!("Audio decode {:.3}s", start.elapsed().as_secs_f64());
    assert_eq!(samples.len(), 207 * 800 * 2);
    crate::report_digest(
        "cuda-audio.f32",
        samples.into_iter().flat_map(f32::to_le_bytes),
    );
}
