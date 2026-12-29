use native::checkpoint::half_to_float as half;
use std::sync::{
    Arc, Condvar, Mutex, OnceLock,
    atomic::{AtomicUsize, Ordering},
};
#[derive(Clone, Copy)]
#[repr(C)]
struct Block {
    q: [i8; 32],
    scale: f32,
}
#[derive(Clone, Copy)]
struct Job {
    weights: usize,
    x: usize,
    y: usize,
    input: usize,
    output: usize,
    frames: usize,
    scales: usize,
    #[cfg(target_arch = "x86_64")]
    avx2: bool,
}
struct Control {
    generation: u64,
    remaining: usize,
    job: Option<Job>,
}
struct Shared {
    control: Mutex<Control>,
    ready: Condvar,
    done: Condvar,
    next: AtomicUsize,
}
struct Pool {
    shared: Arc<Shared>,
    gate: Mutex<()>,
    workers: usize,
}
static POOL: OnceLock<Pool> = OnceLock::new();
static HALF_SCALES: OnceLock<Vec<f32>> = OnceLock::new();
// GGML's Q8_0 activations store d as IEEE binary16, while the quantizer
// computes integer values with the original f32 d and nearest-even rounding.
fn half_scale(value: f32) -> f32 {
    let bits = value.to_bits();
    let exponent = ((bits >> 23) & 255) as i32 - 112;
    let fraction = bits & 0x7fffff;
    let encoded = if exponent >= 31 {
        0x7c00
    } else if exponent < -10 {
        0
    } else if exponent <= 0 {
        let mantissa = fraction | 0x800000;
        let shift = (14 - exponent) as u32;
        (mantissa + (1 << (shift - 1)) - 1 + ((mantissa >> shift) & 1)) >> shift
    } else {
        ((exponent as u32) << 10) + ((fraction + 0xfff + ((fraction >> 13) & 1)) >> 13)
    };
    half(encoded as u16)
}
impl Pool {
    fn new() -> Self {
        let available = std::thread::available_parallelism()
            .map(|x| x.get())
            .unwrap_or(8);
        let workers = std::env::var("NEMOTRON_CPU_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(8)
            .clamp(1, available)
            - 1;
        let shared = Arc::new(Shared {
            control: Mutex::new(Control {
                generation: 0,
                remaining: 0,
                job: None,
            }),
            ready: Condvar::new(),
            done: Condvar::new(),
            next: AtomicUsize::new(0),
        });
        for index in 0..workers {
            let s = shared.clone();
            std::thread::Builder::new()
                .name(format!("nemotron-cpu-{index}"))
                .spawn(move || {
                    let mut generation = 0;
                    loop {
                        let mut state = s.control.lock().unwrap();
                        while state.generation == generation {
                            state = s.ready.wait(state).unwrap();
                        }
                        generation = state.generation;
                        let job = state.job.unwrap();
                        drop(state);
                        work(&s, job);
                        let mut state = s.control.lock().unwrap();
                        state.remaining -= 1;
                        if state.remaining == 0 {
                            s.done.notify_one();
                        }
                    }
                })
                .expect("Unable to start CPU worker");
        }
        Self {
            shared,
            gate: Mutex::new(()),
            workers,
        }
    }
    fn run(&self, job: Job) {
        let _gate = self.gate.lock().unwrap();
        self.shared.next.store(0, Ordering::Relaxed);
        {
            let mut state = self.shared.control.lock().unwrap();
            state.job = Some(job);
            state.remaining = self.workers;
            state.generation += 1;
            self.shared.ready.notify_all();
        }
        work(&self.shared, job);
        let mut state = self.shared.control.lock().unwrap();
        while state.remaining != 0 {
            state = self.shared.done.wait(state).unwrap();
        }
        state.job = None;
    }
}
pub fn linear(x: &[f32], weights: &[u8], input: usize, output: usize) -> Vec<f32> {
    // The worker pool uses raw pointers for the duration of this call.
    assert!(input > 0 && input.is_multiple_of(32));
    assert_eq!(weights.len(), output * (input / 32) * 34);
    assert_eq!(x.len() % input, 0);
    let mut blocks = Vec::with_capacity(x.len() / 32);
    for row in x.as_chunks::<32>().0 {
        let amax = row.iter().map(|x| x.abs()).fold(0., f32::max);
        let scale = amax / 127.;
        let inv = if scale > 0. { 1. / scale } else { 0. };
        let mut q = [0i8; 32];
        for (q, x) in q.iter_mut().zip(row) {
            *q = (*x * inv).round_ties_even().clamp(-127., 127.) as i8;
        }
        blocks.push(Block {
            q,
            scale: half_scale(scale),
        });
    }
    let frames = x.len() / input;
    let mut y = vec![0.; frames * output];
    #[cfg(target_arch = "x86_64")]
    let avx2 =
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
    POOL.get_or_init(Pool::new).run(Job {
        weights: weights.as_ptr() as usize,
        x: blocks.as_ptr() as usize,
        y: y.as_mut_ptr() as usize,
        input,
        output,
        frames,
        scales: HALF_SCALES
            .get_or_init(|| (0..=u16::MAX).map(half).collect())
            .as_ptr() as usize,
        #[cfg(target_arch = "x86_64")]
        avx2,
    });
    y
}
fn work(shared: &Shared, j: Job) {
    let scales = unsafe { std::slice::from_raw_parts(j.scales as *const f32, 65536) };
    let nblocks = j.input / 32;
    let stride = nblocks * 34;
    loop {
        let start = shared.next.fetch_add(16, Ordering::Relaxed);
        if start >= j.output {
            break;
        }
        for row in start..(start + 16).min(j.output) {
            let weights = unsafe {
                std::slice::from_raw_parts((j.weights as *const u8).add(row * stride), stride)
            };
            let mut frame = 0;
            while frame < j.frames {
                let x = unsafe {
                    std::slice::from_raw_parts((j.x as *const Block).add(frame * nblocks), nblocks)
                };
                #[cfg(target_arch = "x86_64")]
                if j.avx2 && frame + 1 < j.frames {
                    let next = unsafe {
                        std::slice::from_raw_parts(
                            (j.x as *const Block).add((frame + 1) * nblocks),
                            nblocks,
                        )
                    };
                    let (a, b) = unsafe { dot_avx2_pair(weights, x, next, scales) };
                    unsafe {
                        (j.y as *mut f32).add(frame * j.output + row).write(a);
                        (j.y as *mut f32).add((frame + 1) * j.output + row).write(b);
                    }
                    frame += 2;
                    continue;
                }
                #[cfg(target_arch = "x86_64")]
                let sum = if j.avx2 {
                    unsafe { dot_avx2(weights, x, scales) }
                } else {
                    dot_scalar(weights, x, scales)
                };
                #[cfg(target_arch = "aarch64")]
                let sum = unsafe { dot_neon(weights, x, scales) };
                #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                let sum = dot_scalar(weights, x, scales);
                unsafe { (j.y as *mut f32).add(frame * j.output + row).write(sum) };
                frame += 1;
            }
        }
    }
}
#[cfg(target_arch = "x86_64")]
fn dot_scalar(w: &[u8], x: &[Block], scales: &[f32]) -> f32 {
    let mut s = 0.;
    for (w, x) in w.as_chunks::<34>().0.iter().zip(x) {
        let dot = w[2..]
            .iter()
            .zip(x.q)
            .map(|(a, b)| *a as i8 as i32 * b as i32)
            .sum::<i32>();
        s += dot as f32 * (scales[u16::from_le_bytes([w[0], w[1]]) as usize] * x.scale);
    }
    s
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(w: &[u8], x: &[Block], scales: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut sum = _mm256_setzero_ps();
    for (w, x) in w.as_chunks::<34>().0.iter().zip(x) {
        let a = unsafe { _mm256_loadu_si256(w.as_ptr().add(2).cast()) };
        let b = unsafe { _mm256_loadu_si256(x.q.as_ptr().cast()) };
        let scale = _mm256_set1_ps(scales[u16::from_le_bytes([w[0], w[1]]) as usize] * x.scale);
        sum = _mm256_fmadd_ps(scale, unsafe { block_dot_avx2(a, b) }, sum);
    }
    unsafe { reduce_avx2(sum) }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2_pair(w: &[u8], x: &[Block], y: &[Block], scales: &[f32]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let mut sx = _mm256_setzero_ps();
    let mut sy = _mm256_setzero_ps();
    for ((w, x), y) in w.as_chunks::<34>().0.iter().zip(x).zip(y) {
        let a = unsafe { _mm256_loadu_si256(w.as_ptr().add(2).cast()) };
        let b = unsafe { _mm256_loadu_si256(x.q.as_ptr().cast()) };
        let c = unsafe { _mm256_loadu_si256(y.q.as_ptr().cast()) };
        let scale = scales[u16::from_le_bytes([w[0], w[1]]) as usize];
        sx = _mm256_fmadd_ps(
            _mm256_set1_ps(scale * x.scale),
            unsafe { block_dot_avx2(a, b) },
            sx,
        );
        sy = _mm256_fmadd_ps(
            _mm256_set1_ps(scale * y.scale),
            unsafe { block_dot_avx2(a, c) },
            sy,
        );
    }
    unsafe { (reduce_avx2(sx), reduce_avx2(sy)) }
}
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn block_dot_avx2(
    a: std::arch::x86_64::__m256i,
    b: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    // Activations exclude -128; the pair sum cannot saturate i16.
    _mm256_cvtepi32_ps(_mm256_madd_epi16(
        _mm256_maddubs_epi16(_mm256_abs_epi8(a), _mm256_sign_epi8(b, a)),
        _mm256_set1_epi16(1),
    ))
}
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn reduce_avx2(sum: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    // Preserve the reference Q8 kernel's lane accumulation and reduction order.
    let sum = _mm_add_ps(_mm256_extractf128_ps::<1>(sum), _mm256_castps256_ps128(sum));
    let sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    _mm_cvtss_f32(_mm_add_ss(sum, _mm_movehdup_ps(sum)))
}
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_neon(w: &[u8], x: &[Block], scales: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let mut sum = 0.;
    for (w, x) in w.as_chunks::<34>().0.iter().zip(x) {
        let mut acc = vdupq_n_s32(0);
        for offset in [0, 16] {
            let a = unsafe { vld1q_s8(w.as_ptr().add(2 + offset).cast()) };
            let b = unsafe { vld1q_s8(x.q.as_ptr().add(offset)) };
            acc = vaddq_s32(acc, vpaddlq_s16(vmull_s8(vget_low_s8(a), vget_low_s8(b))));
            acc = vaddq_s32(acc, vpaddlq_s16(vmull_s8(vget_high_s8(a), vget_high_s8(b))));
        }
        sum +=
            vaddvq_s32(acc) as f32 * (scales[u16::from_le_bytes([w[0], w[1]]) as usize] * x.scale);
    }
    sum
}

#[test]
fn packed_rows_handle_negative_scales_odd_batches_and_worker_boundaries() {
    // With max magnitude 127, the first activation block has unit scale.
    let mut x = vec![0.; 3 * 32];
    x[0] = 127.;
    x[1] = -64.;
    x[64] = -127.;
    let mut weights = Vec::new();
    for i in 0..17u8 {
        weights.extend(if i % 2 == 0 { 0x3800u16 } else { 0xb800u16 }.to_le_bytes());
        weights.extend([i; 32]);
    }
    let y = linear(&x, &weights, 32, 17);
    for i in 0..17 {
        let w = i as f32 * if i % 2 == 0 { 0.5 } else { -0.5 };
        assert_eq!(y[i], 63. * w);
        assert_eq!(y[17 + i], 0.);
        assert_eq!(y[34 + i], -127. * w);
    }
}
