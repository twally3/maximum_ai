//! Centered Hann transforms. Rows hold bins in ascending frequency.
use native::{Result, invalid};
use std::ffi::c_void;

#[derive(Clone, Copy, Default, Debug)]
pub struct Complex(pub f32, pub f32);
impl Complex {
    pub fn norm(self) -> f32 {
        (self.0 * self.0 + self.1 * self.1).sqrt()
    }
    pub fn scale(self, f: f32) -> Self {
        Self(self.0 * f, self.1 * f)
    }
    pub fn unit(self, eps: f32) -> Self {
        self.scale(1. / (self.norm() + eps))
    }
    pub fn advance(self, prev: Self) -> Self {
        Self(
            self.0 * prev.0 + self.1 * prev.1,
            self.1 * prev.0 - self.0 * prev.1,
        )
    }
    pub fn parts(self) -> [f32; 2] {
        [self.0, self.1]
    }
}
unsafe extern "C" {
    fn vDSP_DFT_zop_CreateSetup(prev: *mut c_void, n: usize, direction: i32) -> *mut c_void;
    fn vDSP_DFT_Execute(
        setup: *mut c_void,
        re: *const f32,
        im: *const f32,
        x: *mut f32,
        y: *mut f32,
    );
    fn vDSP_DFT_DestroySetup(setup: *mut c_void);
}
struct Transform {
    setup: *mut c_void,
    window: Vec<f32>,
    re: Vec<f32>,
    im: Vec<f32>,
    x: Vec<f32>,
    y: Vec<f32>,
}
impl Drop for Transform {
    fn drop(&mut self) {
        unsafe { vDSP_DFT_DestroySetup(self.setup) }
    }
}
impl Transform {
    fn new(size: usize, dir: i32) -> Result<Self> {
        let setup = unsafe { vDSP_DFT_zop_CreateSetup(std::ptr::null_mut(), size, dir) };
        if setup.is_null() {
            return Err(invalid("Cannot create FFT"));
        }
        Ok(Self {
            setup,
            window: (0..size)
                .map(|i| 0.5 - 0.5 * (i as f32 * std::f32::consts::TAU / size as f32).cos())
                .collect(),
            re: vec![0.; size],
            im: vec![0.; size],
            x: vec![0.; size],
            y: vec![0.; size],
        })
    }
    fn run(&mut self) {
        unsafe {
            vDSP_DFT_Execute(
                self.setup,
                self.re.as_ptr(),
                self.im.as_ptr(),
                self.x.as_mut_ptr(),
                self.y.as_mut_ptr(),
            )
        }
    }
}

pub fn stft(
    data: &[f32],
    size: usize,
    hop: usize,
    bins: usize,
    reflect: bool,
) -> Result<Vec<Complex>> {
    let mut fft = Transform::new(size, 1)?;
    let mut out = Vec::with_capacity((data.len() / hop + 1) * bins);
    for center in (0..=data.len()).step_by(hop) {
        for (j, v) in fft.re.iter_mut().enumerate() {
            let i = (center + j) as isize - (size / 2) as isize;
            let offset = if reflect {
                let n = data.len() - 1;
                let pos = i.unsigned_abs() % (2 * n);
                pos.min(2 * n - pos)
            } else {
                i as usize
            };
            *v = fft.window[j] * data.get(offset).copied().unwrap_or_default();
        }
        fft.run();
        out.extend((0..bins).map(|i| Complex(fft.x[i], fft.y[i])));
    }
    Ok(out)
}

/// Reconstruct with an implicit final silent frame for Flash decoder spectra.
pub fn inverse(spec: &[Complex], bins: usize, samples: usize) -> Result<Vec<f32>> {
    const N: usize = 4096;
    let mut fft = Transform::new(N, -1)?;
    let mut output = vec![0.; samples];
    let mut norm = vec![0.; samples];
    for t in 0..=samples / 480 {
        let row = spec.get(t * bins..(t + 1) * bins);
        if let Some(row) = row {
            fft.re[0] = row[0].0;
            for (i, &Complex(a, b)) in row.iter().enumerate().skip(1).take(N / 2 - 1) {
                fft.re[i] = a;
                fft.re[N - i] = a;
                fft.im[i] = b;
                fft.im[N - i] = -b;
            }
            fft.re[N / 2] = row.get(N / 2).map_or(0., |v| v.0);
            fft.run();
        }
        let center = t * 480;
        for i in center.saturating_sub(N / 2)..samples.min(center + N / 2) {
            let j = i + N / 2 - center;
            let w = fft.window[j];
            if row.is_some() {
                output[i] += fft.x[j] * w;
            }
            norm[i] += w * w;
        }
    }
    for (x, n) in output.iter_mut().zip(norm) {
        *x /= n * N as f32;
    }
    Ok(output)
}

#[test]
fn reflected_reconstruction() -> Result<()> {
    for n in [2401, 48000] {
        let x: Vec<_> = (0..n).map(|i| (i as f32 * 0.15).sin()).collect();
        let y = inverse(&stft(&x, 4096, 480, 2049, true)?, 2049, n)?;
        assert!(x.iter().zip(y).all(|(x, y)| (x - y).abs() < 2e-6));
    }
    Ok(())
}
