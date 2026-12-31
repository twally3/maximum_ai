pub fn matmul(x: &[f32], w: &[f32], k: usize) -> Vec<f32> {
    let mut out = vec![0.; (x.len() / k).checked_mul(w.len() / k).unwrap()];
    matmul_into(x, w, k, &mut out);
    out
}
pub fn matmul_into(x: &[f32], w: &[f32], k: usize, out: &mut [f32]) {
    let m = x.len() / k;
    let n = w.len() / k;
    assert!(m * k == x.len() && n * k == w.len() && m.max(n).max(k) <= i32::MAX as usize);
    assert_eq!(out.len(), m * n);
    #[cfg(h3_cuda)]
    {
        unsafe extern "C" {
            fn h3_sgemm(x: *const f32, w: *const f32, y: *mut f32, m: i32, n: i32, k: i32) -> bool;
        }
        assert!(
            unsafe {
                h3_sgemm(
                    x.as_ptr(),
                    w.as_ptr(),
                    out.as_mut_ptr(),
                    m as i32,
                    n as i32,
                    k as i32,
                )
            },
            "CUDA FP32 projection failed"
        );
    }
    #[cfg(h3_metal)]
    native::tensor::gemm_cpu(x, w, out, m, n, k, true, k, k, n, 0.);
}
pub struct Linear {
    w: Vec<f32>,
    b: Vec<f32>,
    #[cfg(h3_cuda)]
    device: std::cell::OnceCell<(crate::gpu::Tensor, crate::gpu::Tensor)>,
}
impl Linear {
    pub fn new(w: Vec<f32>, b: Vec<f32>) -> Self {
        assert!(!b.is_empty() && w.len().is_multiple_of(b.len()));
        Self {
            w,
            b,
            #[cfg(h3_cuda)]
            device: std::cell::OnceCell::new(),
        }
    }
    pub fn load(weights: &crate::weights::Weights, k: &str) -> Self {
        Self::new(
            weights.floats(&format!("{k}.weight")),
            weights.floats(&format!("{k}.bias")),
        )
    }
    #[cfg(h3_cuda)]
    pub(crate) fn device_params(&self) -> &(crate::gpu::Tensor, crate::gpu::Tensor) {
        use crate::gpu::Tensor;
        self.device.get_or_init(|| {
            (
                Tensor::fp32(&self.w, self.input_dim()),
                Tensor::fp32(&self.b, self.b.len()),
            )
        })
    }
    pub fn input_dim(&self) -> usize {
        self.w.len() / self.b.len()
    }
    pub fn apply_into(&self, x: &[f32], y: &mut [f32]) {
        matmul_into(x, &self.w, self.input_dim(), y);
        for (v, b) in y.iter_mut().zip(self.b.iter().cycle()) {
            *v += b;
        }
    }
    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0.; (x.len() / self.input_dim()) * self.b.len()];
        self.apply_into(x, &mut y);
        y
    }
}
pub struct Noise(pub u64);
impl Noise {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        (((z ^ (z >> 31)) >> 11) as f64 + 0.5) / 9007199254740992.
    }
    pub fn normal(&mut self) -> f32 {
        ((-2. * self.unit().ln()).sqrt() * (std::f64::consts::TAU * self.unit()).cos()) as f32
    }
}
pub struct Stats {
    mean: Vec<f32>,
    std: Vec<f32>,
}
impl Stats {
    pub fn load(config: &std::path::Path) -> Self {
        let j = native::json::read(config).unwrap();
        let values = |key| {
            j.get(key)
                .unwrap()
                .array()
                .unwrap()
                .iter()
                .map(|v| v.f64().unwrap() as f32)
                .collect()
        };
        Self {
            mean: values("latents_mean"),
            std: values("latents_std"),
        }
    }
    pub fn normalize(&self, x: f32, c: usize) -> f32 {
        (x - self.mean[c]) / self.std[c]
    }
    pub fn restore(&self, x: f32, c: usize) -> f32 {
        x * self.std[c] + self.mean[c]
    }
}
