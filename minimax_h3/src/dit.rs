//! Single-stream video, audio and Qwen conditioning transformer.
use crate::{
    gpu::{self, Tensor, fp},
    math::{Linear, Noise},
    weights::Weights,
};
use std::time::Instant;

pub(crate) use crate::{Kind, Target};
pub struct Condition {
    pub kind: Kind,
    pub grid: [usize; 2], // patch rows, columns
    pub video: Vec<f32>,
    pub audio: Vec<f32>,
}
fn span(n: usize) -> f64 {
    (17 * (n / 5) + [0, 1, 5, 9, 13][n % 5]) as f64 * 5. / 3.
}
fn axis(i: usize, size: usize, area: usize) -> f32 {
    (16. + 32. * (i as f64 - size as f64 / 2.) / (area as f64).sqrt()) as f32
}
struct Layout {
    positions: Vec<[f32; 3]>,
    // Table offsets are timestep index * 3 + modality (video 0, text 1, audio 2).
    rows: Vec<usize>,
    audio: usize,
    video: usize,
}
impl Layout {
    fn visual(&mut self, [h, w]: [usize; 2], count: usize, t: f64, tag: usize) {
        for i in 0..count {
            for y in 0..h {
                for x in 0..w {
                    self.positions.push([
                        (t + span(i)) as f32,
                        axis(y, h, w * h),
                        axis(x, w, w * h),
                    ]);
                    self.rows.push(tag);
                }
            }
        }
    }
    fn sound(&mut self, [h, w]: [usize; 2], count: usize, t: f64, tag: usize) {
        for x in [0, w - 1] {
            for i in 0..count {
                self.positions
                    .push([(t + i as f64) as f32, 0., axis(x, w, w * h)]);
                self.rows.push(tag);
            }
        }
    }
    fn new(target: &Target, tags: &[usize], conditions: &[Condition]) -> Self {
        let mut s = Self {
            positions: (0..tags.len()).map(|i| [i as f32, 0., 0.]).collect(),
            rows: tags.to_vec(),
            audio: 0,
            video: 0,
        };
        let mut clock = tags.len() as f64;
        for c in conditions {
            let a = c.audio.len() / 64;
            let v = c.video.len() / (c.grid[0] * c.grid[1] * 96);
            s.sound(c.grid, a, clock, 11);
            let start = if c.kind == Kind::Last {
                clock + span(target.temporal()) - 5. / 3.
            } else {
                clock
            };
            s.visual(c.grid, v, start, 6);
            clock += match c.kind {
                Kind::Image => 1.,
                Kind::Audio | Kind::Video => span(v).max(a as f64),
                _ => 0.,
            };
        }
        s.audio = s.rows.len();
        s.sound(target.grid, target.samples(), clock, 5);
        s.video = s.rows.len();
        s.visual(target.grid, target.temporal(), clock, 0);
        s
    }
}
fn schedule(points: usize, shift: f32) -> Vec<f32> {
    (0..points)
        .rev()
        .map(|i| {
            let b = i as f32 / (points - 1) as f32;
            shift * b / (1. + (shift - 1.) * b)
        })
        .collect()
}
fn update(x: &mut [f32], v: &[f32], s: &[f32]) {
    assert_eq!(x.len(), v.len());
    let r = s[1] / s[0];
    for (x, v) in x.iter_mut().zip(v) {
        let clean = *x + (1. - (1. - s[0])) * v;
        *x = r * *x + (1. - r) * clean;
        assert!(x.is_finite(), "non-finite velocity");
    }
}
fn times(w: &Weights, video: &[f32], audio: &[f32]) -> Tensor {
    let mut x = vec![];
    for i in 0..video.len() - 1 {
        for t in [1. - video[i], 1. - audio[i], 0.999, 1.] {
            let theta: [f32; 128] = std::array::from_fn(|j| t * 10000f32.powf(-(j as f32) / 128.));
            x.extend(theta.map(f32::cos));
            x.extend(theta.map(f32::sin));
        }
    }
    for k in [1, 2] {
        x = Linear::load(w, &format!("time_embedder.linear_{k}")).apply(&x);
        for v in &mut x {
            *v /= 1. + (-*v).exp();
        }
    }
    Tensor::floats(&x, 2688)
}

fn rotate(x: Tensor, cs: &Tensor, d: usize) -> Tensor {
    assert!(x.n == cs.n || x.n == 2 * cs.n);
    assert_eq!(cs.d, 3 * d / 2);
    let y = x.like();
    let n = x.n * x.d / 2;
    gpu::map("partial_rope", &[&x, cs, &y], &[n, d, x.d / 2, cs.n], n);
    y
}
pub struct Mod<'a> {
    table: &'a Tensor,
    rows: &'a Tensor,
    base: usize,
    stride: usize,
}
impl Mod<'_> {
    fn apply(&self, x: &Tensor, res: Option<&Tensor>, offset: usize) -> Tensor {
        let y = x.like();
        let len = x.n * x.d;
        let start = self.base + offset * x.d;
        assert!(start + x.d * (if res.is_some() { 1 } else { 2 }) <= self.table.n * self.table.d);
        gpu::map(
            "modulation",
            &[x, res.unwrap_or(x), self.table, self.rows, &y],
            &[len, x.d, start, self.stride, res.is_some() as usize],
            len,
        );
        y
    }
}
// The text refiner shares the attention/MLP core. Decoder blocks replace
// learned Q/K weights with unit RMSNorm and use static residual scales.
pub struct Decoder<'a> {
    pub unit: &'a Tensor,
    pub batch: usize,
}
pub fn block(
    w: &Weights,
    x: &Tensor,
    name: &str,
    cs: Option<&Tensor>,
    ada: Option<Mod>,
    decoder: Option<Decoder>,
) -> Tensor {
    let weight = |key: &str| w.get(&format!("{name}.{key}.weight"));
    let project = |x: &Tensor, key: &str| w.linear(x, &format!("{name}.{key}"));
    let norm = |x: &Tensor, i: usize| {
        let z = x.rms_h3(weight(&format!("norm{i}")));
        if let Some(m) = &ada {
            m.apply(&z, None, 3 * (i - 1))
        } else {
            z
        }
    };
    let skip = |x: &Tensor, z: Tensor, i: usize| {
        if let Some(m) = &ada {
            m.apply(&z, Some(x), 3 * i - 1)
        } else if decoder.is_some() {
            let table = w.get(&format!("{name}.scale{i}"));
            assert_eq!(table.n * table.d, x.d);
            Mod {
                table,
                rows: table,
                base: 0,
                stride: 0,
            }
            .apply(&z, Some(x), 0)
        } else {
            x.add(&z)
        }
    };
    let x = {
        let z = norm(x, 1);
        let d = if decoder.is_some() { 64 } else { 128 };
        let qk = |key: &str| {
            let r = project(&z, &format!("attn.to_{key}"));
            let scale = decoder
                .as_ref()
                .map(|decoder| decoder.unit)
                .unwrap_or_else(|| weight(&format!("attn.norm_{key}")));
            let r = r.view(d).rms_h3(scale).view(r.d);
            if let Some(cs) = cs {
                rotate(r, cs, d)
            } else {
                r
            }
        };
        let (q, k, v) = (qk("q"), qk("k"), project(&z, "attn.to_v"));
        let a = if let Some(decoder) = &decoder {
            q.batched_attention(&k, &v, d, decoder.batch)
        } else {
            q.joint_attention(&k, &v, d)
        };
        skip(x, project(&a, "attn.to_out.0"), 1)
    };
    let z = norm(&x, 2);
    // Expand each Q8 matrix once per block, even for multiple row tiles.
    let up = w.projection(&format!("{name}.ff.net.0.proj"));
    let down = w.projection(&format!("{name}.ff.net.2"));
    let ff = |z: &Tensor| {
        let a = up(z);
        let b = Tensor::new(a.n, a.d / 2);
        let len = b.n * b.d;
        gpu::map("packed_swiglu", &[&a, &b], &[len, b.d], len);
        down(&b)
    };
    let y = if z.n <= 8192 {
        ff(&z)
    } else {
        let y = z.like();
        for start in (0..z.n).step_by(8192) {
            let part = Tensor::new(8192.min(z.n - start), z.d);
            z.copy_to(start, &part, 0, part.n);
            ff(&part).copy_to(0, &y, start, part.n);
        }
        y
    };
    skip(&x, y, 2)
}

// Compare the outputs of the first block with those at the last full
// evaluation. A large video grid must never hide a change in the audio.
fn drift(x: &Tensor, previous: &Tensor, layout: &Layout) -> [f64; 2] {
    assert_eq!((x.n, x.d), (previous.n, previous.d));
    let stats = Tensor::new(x.n - layout.audio, 4);
    gpu::run(
        "row_drift",
        &[x, previous, &stats],
        &[stats.n, layout.audio, x.d],
        stats.n.div_ceil(8),
        1,
        256,
    );
    let data = stats.read();
    let (audio, video) = data.split_at(4 * (layout.video - layout.audio));
    [audio, video].map(|rows| {
        let mut diff = 0.;
        let mut norm = 0.;
        let float = |lo: u16, hi: u16| f32::from_bits(u32::from(lo) | (u32::from(hi) << 16)) as f64;
        for &[a, b, c, d] in rows.as_chunks::<4>().0 {
            diff += float(a, b);
            norm += float(c, d);
        }
        diff / norm
    })
}

fn reuse(x: &Tensor, previous: &Tensor, output: &Tensor) -> Tensor {
    assert_eq!((x.n, x.d), (previous.n, previous.d));
    assert_eq!((x.n, x.d), (output.n, output.d));
    let y = x.like();
    let len = x.n * x.d;
    gpu::map("reuse_residual", &[x, previous, output, &y], &[len], len);
    y
}

// Keep the input and output of the middle 47 blocks from one full pass.
// Never feed an approximation back into the cache. Always evaluate the
// first block to measure drift, and the final two to refine both modalities.
#[derive(Default)]
struct ResidualCache {
    saved: Option<(Tensor, Tensor)>,
    consecutive: usize,
}

impl ResidualCache {
    fn middle(
        &mut self,
        x: Tensor,
        layout: &Layout,
        threshold: f64,
        step: usize,
        evaluations: usize,
        evaluate: impl FnOnce(Tensor) -> Tensor,
    ) -> (Tensor, bool) {
        // Run the first three and last two evaluations in full. Only retain
        // tensors if the following step can actually use them.
        let eligible = |i: usize| threshold > 0. && i >= 3 && i + 2 < evaluations;
        if eligible(step)
            && self.consecutive < 2
            && let Some((previous, output)) = &self.saved
            && drift(&x, previous, layout).iter().all(|&d| d <= threshold)
        {
            self.consecutive += 1;
            return (reuse(&x, previous, output), true);
        }
        self.saved = None;
        self.consecutive = 0;
        let input = eligible(step + 1).then(|| x.clone());
        let y = evaluate(x);
        self.saved = input.map(|x| (x, y.clone()));
        (y, false)
    }
}

// Ignore the first evaluation (weight loading). Alternate in ABBA order
// to reduce clock drift bias. Cached passes would invalidate the timings.
#[derive(Default)]
struct ProjectionTrial {
    metal: f64,
    split: f64,
}
impl ProjectionTrial {
    fn record(&mut self, step: usize, seconds: f64) -> bool {
        match step {
            1 | 4 => self.metal += seconds,
            2 | 3 => self.split += seconds,
            _ => (),
        }
        match step {
            0 | 3 => false, // next evaluation uses Metal alone
            1 | 2 => true,
            _ => self.split < self.metal,
        }
    }
}

pub fn generate(
    w: &Weights,
    text: Tensor,
    tags: &[usize],
    conditions: &[Condition],
    target: &Target,
    rng: &mut Noise,
    sampling: crate::adapter::Sampling,
) -> (Vec<f32>, Vec<f32>) {
    let threshold = sampling.cache_threshold;
    let layout = Layout::new(target, tags, conditions);
    let n = layout.rows.len();
    eprintln!("Denoising {n} tokens");
    assert!(
        n <= 65536,
        "Use fewer references or a smaller canvas to fit memory"
    );
    let rows = Tensor::limits(&layout.rows);
    let cs = Tensor::phases(n, 96, |i, j| {
        layout.positions[i][j / 16] * 10000f32.powf(-((j % 16) as f32) / 16.)
    });
    let mut context = w.linear(&text, "context_embedder");
    for i in 0..2 {
        context = block(
            w,
            &context,
            &format!("token_refiner.refiner_blocks.{i}"),
            None,
            None,
            None,
        );
    }
    context = context.rms_h3(w.get("token_refiner.final_norm.weight"));
    let vi = Linear::load(w, "proj_in");
    let ai = Linear::load(w, "audio_proj_in");
    let output = sampling.heads.unwrap_or_else(|| {
        vec![(
            Linear::load(w, "proj_out"),
            Linear::load(w, "audio_proj_out"),
        )]
    });
    assert!(output.len() == 1 || output.len() == target.steps - 1);
    let prefix = Tensor::new(layout.audio, 5376);
    context.copy_to(0, &prefix, 0, text.n);
    let mut dst = text.n;
    for c in conditions {
        for (data, proj) in [(&c.audio, &ai), (&c.video, &vi)] {
            if data.is_empty() {
                continue;
            }
            let z = Tensor::floats(&proj.apply(data), 5376);
            z.copy_to(0, &prefix, dst, z.n);
            dst += z.n;
        }
    }
    assert_eq!(layout.audio, dst);
    drop(context);
    drop(text);
    let (vs, asig) = (
        schedule(target.steps, sampling.video_shift),
        schedule(target.steps, 3.),
    );
    let t = times(w, &vs, &asig);
    let out_table = w.linear(&t, "norm_out.linear");
    // Each AdaLN layer is 260M parameters. Evaluate all timesteps in a
    // single pass, then retain only small immutable modulation tables.
    let mut tables = vec![];
    for i in 0..50 {
        tables.push(w.linear(&t, &format!("transformer_blocks.{i}.adaln_proj.linear")));
        gpu::submit();
    }
    gpu::trim();
    let mut draw = |len| (0..len).map(|_| rng.normal()).collect::<Vec<_>>();
    let mut video = draw((n - layout.video) * 96);
    let mut audio = draw((layout.video - layout.audio) * 32);
    let mut cache = ResidualCache::default();
    let split = gpu::split_projections();
    let mut trial = (split && n >= 2048 && threshold == 0. && target.steps >= 10)
        .then(ProjectionTrial::default);
    for step in 0..target.steps - 1 {
        let now = Instant::now();
        let x = Tensor::new(n, 5376);
        prefix.copy_to(0, &x, 0, prefix.n);
        for (start, data, proj) in [(layout.audio, &audio, &ai), (layout.video, &video, &vi)] {
            let z = Tensor::floats(&proj.apply(data), 5376);
            z.copy_to(0, &x, start, z.n);
        }
        let layers = |mut x: Tensor, range: std::ops::Range<usize>| {
            for i in range {
                let table = &tables[i];
                let m = Mod {
                    table,
                    rows: &rows,
                    base: 4 * step * table.d,
                    stride: 6 * x.d,
                };
                x = block(
                    w,
                    &x,
                    &format!("transformer_blocks.{i}"),
                    Some(&cs),
                    Some(m),
                    None,
                );
                gpu::submit();
            }
            x
        };
        let first = layers(x, 0..1);
        let (middle, reused) =
            cache.middle(first, &layout, threshold, step, target.steps - 1, |x| {
                layers(x, 1..48)
            });
        let x = layers(middle, 48..50);
        if step == 0 && std::env::var_os("MEM").is_some() {
            gpu::log_memory();
        }
        let head = |start: usize, end: usize, idx: usize, proj: &Linear| {
            let z = Tensor::new(end - start, 5376);
            x.copy_to(start, &z, 0, z.n);
            let z = z.rms_h3(w.get("norm_out.norm.weight"));
            let m = Mod {
                table: &out_table,
                rows: &rows,
                base: (4 * step + idx) * out_table.d,
                stride: 0,
            };
            let values: Vec<_> = m.apply(&z, None, 0).read().into_iter().map(fp).collect();
            proj.apply(&values)
        };
        let (vo, ao) = &output[if output.len() == 1 { 0 } else { step }];
        update(&mut video, &head(layout.video, n, 0, vo), &vs[step..]);
        update(
            &mut audio,
            &head(layout.audio, layout.video, 1, ao),
            &asig[step..],
        );
        let elapsed = now.elapsed().as_secs_f64();
        eprintln!(
            "Step {}/{}  {:.2}s{}",
            step + 1,
            target.steps - 1,
            elapsed,
            if reused { " (cached)" } else { "" }
        );
        if let Some(benchmark) = &mut trial {
            let use_split = benchmark.record(step, elapsed);
            gpu::set_split_projections(use_split);
            if step == 4 {
                eprintln!(
                    "Projections: Metal {:.2}s/step, split {:.2}s/step, continuing with {}",
                    benchmark.metal / 2.,
                    benchmark.split / 2.,
                    if use_split { "split" } else { "Metal" }
                );
                trial = None;
            }
        }
    }
    gpu::set_split_projections(split);
    (video, audio)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires Metal"]
    fn residual_cache() {
        let _guard = gpu::init();
        let layout = Layout {
            positions: vec![],
            rows: vec![],
            audio: 1,
            video: 2,
        };
        // Uneven modality lengths, partial SIMD groups and a large prefix
        // change that must not be counted as a target change.
        let input = |prefix, audio, video| {
            let mut rows = vec![video; 11 * 35];
            rows[..35].fill(prefix);
            rows[35..70].fill(audio);
            Tensor::floats(&rows, 35)
        };
        let x = input(0., 1., 2.);
        let changed = input(400., 1.25, 2.125);
        assert_eq!(drift(&changed, &x, &layout), [0.25, 0.0625]);
        let mut cache = ResidualCache::default();
        for step in 0..11 {
            let v = if step < 3 { x.clone() } else { changed.clone() };
            let (out, hit) = cache.middle(v, &layout, 0.1, step, 11, |v| v.add(&v));
            // Step 3 misses on audio alone. Two hits force a refresh.
            assert_eq!(hit, matches!(step, 4 | 5 | 7 | 8));
            if hit {
                assert!(changed.add(&changed).read() == out.read());
            }
        }
        assert!(cache.saved.is_none());
        for step in 0..11 {
            let (_, hit) = cache.middle(x.clone(), &layout, 0., step, 11, |v| v);
            assert!(!hit && cache.saved.is_none());
        }
        let updated = input(0., 1.0625, 2.125);
        let y = reuse(&updated, &x, &x.add(&x));
        assert!(y.read() == input(0., 2.0625, 4.125).read());
    }
    #[test]
    fn projection_timing() {
        for (cost, choice) in [(1., true), (2., false), (3., false)] {
            let mut trial = ProjectionTrial::default();
            let sequence = [20., 2., cost, cost, 2.]
                .into_iter()
                .enumerate()
                .map(|(i, t)| trial.record(i, t))
                .collect::<Vec<_>>();
            assert_eq!(sequence, [false, true, true, false, choice]);
        }
    }

    #[test]
    fn two_clocks() {
        let v = schedule(3, 12.);
        let a = schedule(3, 3.);
        assert_eq!(v, [1., 12. / 13., 0.]);
        assert_eq!(a, [1., 0.75, 0.]);
        let mut x = [2., 3.];
        for s in a.windows(2) {
            update(&mut x, &[1., -2.], s);
        }
        assert_eq!(x, [3., 1.]);
    }
    #[test]
    fn first_last() {
        let target = Target {
            grid: [2, 2],
            frames: 124,
            steps: 3,
        };
        let anchors = [Kind::First, Kind::Last].map(|kind| Condition {
            kind,
            grid: [2, 2],
            audio: vec![],
            video: vec![0.; 384],
        });
        let l = Layout::new(&target, &[1, 0, 1], &anchors);
        assert_eq!(target.temporal(), 37);
        assert_eq!(target.samples(), 207);
        assert_eq!(l.rows[..11], [1, 0, 1, 6, 6, 6, 6, 6, 6, 6, 6]);
        assert_eq!(l.audio, 11);
        assert_eq!(l.video, 425);
        assert_eq!(l.positions[3], l.positions[l.video]);
        assert_eq!(l.positions[7][0], 208.);
        assert_eq!(l.positions[l.audio], [3., 0., 0.]);
        assert_eq!(l.positions[l.audio + 207], [3., 0., 16.]);
        assert_eq!(l.rows.len(), 573);
    }
    #[test]
    fn ordered_references() {
        let target = Target {
            grid: [1, 1],
            frames: 22,
            steps: 2,
        };
        let refs = [
            (Kind::Image, 1, 0),
            (Kind::Audio, 0, 4),
            (Kind::Video, 7, 37),
        ]
        .map(|(kind, v, a)| Condition {
            kind,
            grid: [1, 1],
            video: vec![0.; 96 * v],
            audio: vec![0.; 64 * a],
        });
        let l = Layout::new(&target, &[1], &refs);
        assert_eq!(l.rows[1], 6);
        assert_eq!(l.rows[2], 11);
        assert_eq!(l.positions[10][0], 6.);
        assert_eq!(l.positions[84][0], 6.);
        assert_eq!(l.positions[l.audio][0], 43.);
        assert_eq!(l.positions[l.video][0], 43.);
    }
    #[test]
    #[ignore = "Metal benchmark using the first H3 weight shard"]
    fn benchmark_block() {
        let _pool = crate::Pool::new();
        let _guard = gpu::init();
        let w = Weights::open(&[crate::model::first_block().unwrap()]);
        let t = times(&w, &[0.9, 0.], [0.65, 0.].as_slice());
        let table = w.linear(&t, "transformer_blocks.0.adaln_proj.linear");
        let lengths: &[usize] = if std::env::var_os("H3_RESOLUTION_BENCH").is_some() {
            &[2676, 5784, 19326, 37752]
        } else {
            &[128, 1024, 6144]
        };
        for &n in lengths {
            let x = Tensor::upload(n, 5376, |s| {
                for (i, v) in s.iter_mut().enumerate() {
                    *v = gpu::bf(((i * 13 % 257) as f32 - 128.) / 128.)
                }
            });
            let cs = Tensor::phases(n, 96, |i, j| {
                (i % 31) as f32 * 10000f32.powf(-((j % 16) as f32) / 16.)
            });
            let rows = Tensor::limits(&(0..n).map(|i| [0, 1, 5, 6, 11][i % 5]).collect::<Vec<_>>());
            let eval = || {
                block(
                    &w,
                    &x,
                    "transformer_blocks.0",
                    Some(&cs),
                    Some(Mod {
                        table: &table,
                        rows: &rows,
                        base: 0,
                        stride: 6 * 5376,
                    }),
                    None,
                )
            };
            let result = eval().read();
            assert!(result.iter().all(|&v| fp(v).is_finite()));
            if n >= 2048 && gpu::set_split_projections(false) {
                let reference = eval().read();
                gpu::set_split_projections(true);
                let differences = reference
                    .iter()
                    .zip(&result)
                    .filter(|(a, b)| a != b)
                    .count();
                assert_eq!(
                    differences, 0,
                    "{n} tokens: split projections changed block output"
                );
            }
            if n == 128 {
                // Packed block 0, source commit 436db55. Leave room for
                // differences in BF16 arithmetic across Metal devices.
                assert_eq!(result.len(), 128 * 5376);
                let rms = (result
                    .iter()
                    .map(|&v| f64::from(fp(v)).powi(2))
                    .sum::<f64>()
                    / result.len() as f64)
                    .sqrt();
                assert!((rms - 53.6889).abs() < 0.6, "unexpected block RMS {rms}");
            }
            if n == 128
                && let Ok(file) = std::env::var("H3_COMPARE")
            {
                let data: Vec<u8> = result.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(file, data).unwrap();
            }
            let mut elapsed = [0.; 5];
            for t in &mut elapsed {
                let start = Instant::now();
                eval();
                gpu::wait();
                *t = start.elapsed().as_secs_f64() * 1000.;
            }
            elapsed.sort_by(f64::total_cmp);
            eprintln!("{n} tokens: {:.2} ms median {elapsed:?}", elapsed[2]);
            gpu::trim();
        }
    }
}
