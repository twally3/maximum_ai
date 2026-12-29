use crate::{
    Reuse,
    gpu::{Tensor, bf},
};
use native::{Result, json};
use std::path::Path;

impl Reuse {
    fn reuse(self, i: usize, steps: usize, turbo: bool) -> bool {
        if steps < 8 || i >= steps {
            return false;
        }
        match self {
            Self::Off => false,
            // The saved Turbo schedule has a dense high-noise region.
            Self::Taylor if turbo && steps == 8 => matches!(i, 1 | 3 | 4 | 6),
            // Shifted base schedules keep two full evaluations at each end.
            Self::Taylor => i >= 2 && i < steps - 2 && i.is_multiple_of(2),
            Self::Light | Self::Balanced => {
                let period = if self == Self::Light { 4 } else { 2 };
                i >= 2 && i < steps - steps.div_ceil(4) && (i - 2).is_multiple_of(period)
            }
        }
    }
}

#[test]
fn reuse_schedules() {
    for n in 1..=100 {
        for policy in [Reuse::Off, Reuse::Light, Reuse::Balanced] {
            for i in 0..=n {
                if policy.reuse(i, n, false) {
                    assert!(n >= 8 && i >= 2 && i < n * 3 / 4);
                    assert!(!policy.reuse(i - 1, n, false));
                }
            }
        }
    }
    let count = |p: Reuse, n| (0..n).filter(|&i| p.reuse(i, n, false)).count();
    assert_eq!(count(Reuse::Off, 40), 0);
    assert_eq!((count(Reuse::Light, 8), count(Reuse::Balanced, 8)), (1, 2));
    assert_eq!(
        (count(Reuse::Light, 40), count(Reuse::Balanced, 40)),
        (7, 14)
    );
}

pub struct Schedule {
    pub sigmas: Vec<f32>,
    turbo: bool,
}

/// Only full evaluations become anchors, including across consecutive skips.
pub struct History<'a> {
    schedule: &'a Schedule,
    mode: Reuse,
    older: Option<(f32, Tensor)>,
    latest: Option<(f32, Tensor)>,
}

fn slope_scale(old: f32, last: f32, now: f32) -> Option<f32> {
    let span = last - old;
    (span.abs() > 1e-6).then(|| (now - last) / span)
}

impl<'a> History<'a> {
    pub fn new(schedule: &'a Schedule, mode: Reuse) -> Self {
        Self {
            schedule,
            mode,
            older: None,
            latest: None,
        }
    }

    pub fn velocity(
        &mut self,
        i: usize,
        predict: impl FnOnce(f32) -> Tensor,
    ) -> (Tensor, &'static str) {
        let schedule = self.schedule;
        let sigma = schedule.sigmas[i];
        let steps = schedule.sigmas.len() - 1;
        if self.mode.reuse(i, steps, schedule.turbo) {
            let (last, v) = self.latest.as_ref().expect("missing full prediction");
            if let Some((old, u)) = &self.older
                && let Some(ratio) = slope_scale(*old, *last, sigma)
            {
                return (v.extrapolate(u, ratio), " (extrapolated)");
            }
            return (v.clone(), " (reused)");
        }
        let v = predict(sigma);
        if self.mode == Reuse::Taylor {
            self.older = self.latest.take();
            self.latest = Some((sigma, v.clone()));
        } else if self.mode.reuse(i + 1, steps, schedule.turbo) {
            self.latest = Some((sigma, v.clone()));
        } else {
            self.latest = None;
        }
        (v, "")
    }
}

pub struct Scheduler {
    saved: Vec<f32>,
    config: json::Value,
}
impl Scheduler {
    pub fn load(path: &Path) -> Result<Self> {
        let index = json::read(path.join("model_index.json"))?;
        let config = json::read(path.join("scheduler/scheduler_config.json"))?;
        let saved = match index.optional("sample_sigmas") {
            None | Some(json::Value::Null) => vec![],
            Some(values) => values
                .array()?
                .iter()
                .map(|v| Ok(v.f64()? as f32))
                .collect::<Result<_>>()?,
        };
        Ok(Self { saved, config })
    }

    pub fn schedule(&self, tokens: usize, steps: usize) -> Result<Schedule> {
        let turbo = !self.saved.is_empty();
        let mut sigmas = if turbo {
            self.saved.clone()
        } else {
            let mut values = Vec::new();
            values.try_reserve_exact(steps)?;
            values.extend((1..=steps).rev().map(|i| i as f32 / steps as f32));
            values
        };
        let cfg = &self.config;
        let num = |s| -> Result<f32> { Ok(cfg.get(s)?.f64()? as f32) };
        if cfg.get("use_dynamic_shifting")?.boolean()? {
            let fraction = (tokens as f32 - num("base_image_seq_len")?)
                / (num("max_image_seq_len")? - num("base_image_seq_len")?);
            sigmas = shift(
                sigmas,
                num("base_shift")? + fraction * (num("max_shift")? - num("base_shift")?),
                num("shift_terminal")?,
            );
        } else {
            assert_eq!(num("shift")?, 1.);
            sigmas.push(0.);
        }
        Ok(Schedule { sigmas, turbo })
    }
}
fn shift(mut s: Vec<f32>, mu: f32, terminal: f32) -> Vec<f32> {
    let m = mu.exp();
    for x in &mut s {
        *x = m / (m + (1. / *x - 1.));
    }
    if s.len() > 1 {
        let scale = (1. - s.last().unwrap()) / (1. - terminal);
        for x in &mut s {
            *x = 1. - (1. - *x) / scale;
        }
    }
    s.push(0.);
    s
}

// MT19937 and 8-pair Box-Muller ordering match the CPU generator used
// by the Turbo examples. Generate channel-first, pack into token-major.
pub fn noise(seed: u32, tokens: usize) -> Vec<u16> {
    let mut state = [0u32; 624];
    state[0] = seed;
    for i in 1..624 {
        let x = state[i - 1];
        state[i] = 1812433253u32
            .wrapping_mul(x ^ (x >> 30))
            .wrapping_add(i as u32);
    }
    let mut i = 0;
    let mut uniform = || {
        let y = (state[i] & 0x80000000) | (state[(i + 1) % 624] & 0x7fffffff);
        let mut x = state[(i + 397) % 624] ^ (y >> 1) ^ ((y & 1) * 0x9908b0df);
        state[i] = x;
        i = (i + 1) % 624;
        x ^= x >> 11;
        x ^= (x << 7) & 0x9d2c5680;
        x ^= (x << 15) & 0xefc60000;
        x ^= x >> 18;
        (x & 0xffffff) as f32 / 16777216.
    };
    let mut out = vec![0; tokens * 64];
    let pack = |i: usize| i % tokens * 64 + i / tokens;
    for offset in (0..out.len()).step_by(16) {
        let u: [f32; 16] = std::array::from_fn(|_| uniform());
        for j in 0..8 {
            let r = (-2. * (1. - u[j]).ln()).sqrt();
            let (sin, cos) = ((std::f64::consts::TAU * u[j + 8] as f64) as f32).sin_cos();
            out[pack(offset + j)] = bf(r * cos);
            out[pack(offset + j + 8)] = bf(r * sin);
        }
    }
    out
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cpu_generator() {
        let n = noise(42, 16);
        let expected = [
            1.9296875,
            1.484375,
            0.90234375,
            -2.109375,
            0.6796875,
            -1.234375,
            -0.04296875,
            -1.6015625,
            -0.75390625,
            1.6484375,
            -0.392_578_13,
            -1.40625,
            -0.7265625,
            -0.55859375,
            -0.76953125,
            0.76171875,
        ];
        for (i, y) in expected.iter().enumerate() {
            assert_eq!(n[64 * i], bf(*y))
        }
    }
    #[test]
    fn shifted_schedule() {
        let s = shift(vec![1., 0.75, 0.5, 0.25], 0.9, 0.02);
        assert_eq!(s[0], 1.);
        assert_eq!(s[4], 0.);
        assert!((s[3] - 0.02).abs() < 1e-6);
        assert!(s.windows(2).all(|p| p[0] > p[1]));
    }
}

#[test]
fn taylor_schedules() {
    let full = |n, turbo| {
        (0..n)
            .filter(|&i| !Reuse::Taylor.reuse(i, n, turbo))
            .collect::<Vec<_>>()
    };
    assert_eq!(full(8, true), [0, 2, 5, 7]);
    assert_eq!(full(8, false), [0, 1, 3, 5, 6, 7]);
    assert_eq!(full(40, false).len(), 22);
    for n in 1..8 {
        assert_eq!(full(n, false).len(), n);
    }
    assert_eq!(slope_scale(1., 0.75, 0.25), Some(2.));
    assert_eq!(slope_scale(0.5, 0.5, 0.25), None);
}

#[test]
#[ignore = "requires Metal"]
fn taylor_uses_only_full_evaluations() {
    let _device = crate::gpu::init().unwrap();
    let schedule = Schedule {
        turbo: true,
        sigmas: vec![1., 0.9375, 0.875, 0.8125, 0.75, 0.625, 0.5, 0.25, 0.],
    };
    let mut history = History::new(&schedule, Reuse::Taylor);
    let mut calls = Vec::new();
    let mut values = Vec::new();
    for i in 0..8 {
        let (v, _) = history.velocity(i, |_| {
            calls.push(i);
            Tensor::floats(&[i as f32], 1)
        });
        values.push(crate::gpu::fp(v.read()[0]));
    }
    assert_eq!(calls, [0, 2, 5, 7]);
    assert_eq!(values, [0., 0., 2., 3., 4., 5., 6.5, 7.]);
}

#[test]
#[ignore = "requires both cached pipelines"]
fn model_schedules() {
    let turbo = Scheduler::load(crate::releases::cached("turbo").path()).unwrap();
    let base = Scheduler::load(crate::releases::cached("base").path()).unwrap();
    let expected = [
        1., 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.,
    ];
    assert_eq!(turbo.schedule(4096, 40).unwrap().sigmas, expected);
    assert_eq!(turbo.schedule(16384, 12).unwrap().sigmas, expected);
    let steps = base.schedule(16384, 40).unwrap().sigmas;
    assert_eq!(steps.len(), 41);
    assert!((steps[39] - 0.02).abs() < 1e-6);
    assert!(steps[1] > base.schedule(4096, 40).unwrap().sigmas[1]);
}
