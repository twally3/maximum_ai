//! Centered periodic-Hann STFT. The network omits two boundary frames on
//! each side and the Nyquist bin. Synthesis restores those bins as zeros.
use super::*;
use std::ffi::c_void;
const N: usize = 4096;
const HOP: usize = N / 4;
const PAD: usize = HOP * 3 / 2;
unsafe extern "C" {
    fn vDSP_DFT_zop_CreateSetup(prev: *mut c_void, n: usize, dir: i32) -> *mut c_void;
    fn vDSP_DFT_Execute(
        plan: *mut c_void,
        re: *const f32,
        im: *const f32,
        r: *mut f32,
        i: *mut f32,
    );
    fn vDSP_DFT_DestroySetup(plan: *mut c_void);
}
struct Fft {
    plan: *mut c_void,
    re: Vec<f32>,
    im: Vec<f32>,
    r: Vec<f32>,
    i: Vec<f32>,
}
impl Drop for Fft {
    fn drop(&mut self) {
        unsafe { vDSP_DFT_DestroySetup(self.plan) }
    }
}
impl Fft {
    fn new(dir: i32) -> Result<Self> {
        let plan = unsafe { vDSP_DFT_zop_CreateSetup(std::ptr::null_mut(), N, dir) };
        if plan.is_null() {
            return Err(invalid("Cannot initialize HTDemucs FFT"));
        }
        Ok(Self {
            plan,
            re: vec![0.; N],
            im: vec![0.; N],
            r: vec![0.; N],
            i: vec![0.; N],
        })
    }
    fn run(&mut self) {
        unsafe {
            vDSP_DFT_Execute(
                self.plan,
                self.re.as_ptr(),
                self.im.as_ptr(),
                self.r.as_mut_ptr(),
                self.i.as_mut_ptr(),
            )
        }
    }
}
fn window() -> Vec<f32> {
    (0..N)
        .map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / N as f32).cos())
        .collect()
}
pub fn analyze(x: &[f32]) -> Result<Vec<f32>> {
    let mut fft = Fft::new(1)?;
    let mut out = vec![0.; N / 2 * FRAMES * 4];
    let win = window();
    for t in 0..FRAMES {
        for ch in 0..2 {
            for (i, v) in fft.re.iter_mut().enumerate() {
                let j = (t * HOP + i).abs_diff(PAD);
                let src = if j >= SEGMENT { 2 * SEGMENT - 2 - j } else { j };
                *v = win[i] * x[src * 2 + ch];
            }
            fft.run();
            for f in 0..N / 2 {
                let a = (f * FRAMES + t) * 4 + 2 * ch;
                out[a] = fft.r[f] / 64.;
                out[a + 1] = fft.i[f] / 64.;
            }
        }
    }
    Ok(out)
}
pub fn synthesize(
    freq: &[f32],
    time: &[f32],
    fs: Stats,
    ts: Stats,
    channels: usize,
    selected: std::ops::Range<usize>,
) -> Result<Vec<Vec<f32>>> {
    let win = window();
    std::thread::scope(|scope| {
        let mut jobs = vec![];
        for ch in selected {
            let win = &win;
            jobs.push(scope.spawn(move || -> Result<Vec<f32>> {
                let mut fft = Fft::new(-1)?;
                let mut accum = vec![0.; N + HOP * (FRAMES - 1)];
                for t in 0..FRAMES {
                    for f in 0..N / 2 {
                        let a = 2 * ((f * FRAMES + t) * channels + ch);
                        let r = freq[a] * fs.std + fs.mean;
                        let i = freq[a + 1] * fs.std + fs.mean;
                        fft.re[f] = r;
                        fft.im[f] = i;
                        if f > 0 {
                            fft.re[N - f] = r;
                            fft.im[N - f] = -i;
                        }
                    }
                    fft.run();
                    for ((a, r), w) in accum[t * HOP..].iter_mut().zip(&fft.r).zip(win) {
                        *a += r * w
                    }
                }
                // Squared periodic Hann windows at 75% overlap sum to 1.5.
                let mut out = vec![0.; SEGMENT];
                for (i, v) in out.iter_mut().enumerate() {
                    *v = accum[PAD + i] / (64. * 1.5) + time[i * channels + ch] * ts.std + ts.mean
                }
                Ok(out)
            }));
        }
        jobs.into_iter().map(|h| h.join().unwrap()).collect()
    })
}
