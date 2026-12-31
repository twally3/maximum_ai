#[cfg(any(feature = "metal", test))]
use native::Result;
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Sampler {
    Euler,
    #[default]
    Midpoint,
    Ab3,
}
#[derive(Clone, Debug)]
pub struct Render {
    pub sampler: Sampler,
    pub steps: usize,
    pub cfg_scale: f32,
    pub whole_song: bool,
    pub redo: usize,
    pub fixed_window: bool,
}
impl Default for Render {
    fn default() -> Self {
        Self {
            sampler: Sampler::Midpoint,
            steps: 16,
            cfg_scale: 1.,
            whole_song: false,
            redo: 16,
            fixed_window: false,
        }
    }
}

// The pinned release has shift 1. On this uniform descending grid the
// Lagrange integrals reduce to the classic Adams-Bashforth coefficients.
#[cfg(any(feature = "metal", test))]
pub(crate) fn integrate(
    mut x: Vec<f32>,
    options: &Render,
    strength: f32,
    mut step_done: impl FnMut(usize),
    mut velocity: impl FnMut(&[f32], f32, bool) -> Result<Vec<f32>>,
) -> Result<Vec<f32>> {
    let mut history: Vec<Vec<f32>> = Vec::new();
    let h = strength / options.steps as f32;
    for i in 0..options.steps {
        let t = strength - i as f32 * h;
        let v = velocity(&x, t, false)?;
        if options.sampler == Sampler::Midpoint || (options.sampler == Sampler::Ab3 && i == 0) {
            let mid: Vec<_> = x.iter().zip(&v).map(|(x, v)| x - h * 0.5 * v).collect();
            let second = velocity(&mid, t - h * 0.5, true)?;
            for (value, v) in x.iter_mut().zip(second) {
                *value -= h * v
            }
        } else {
            for j in 0..x.len() {
                let slope = match history.len() {
                    0 => v[j],
                    1 => 1.5 * v[j] - 0.5 * history[0][j],
                    _ => (23. * v[j] - 16. * history[0][j] + 5. * history[1][j]) / 12.,
                };
                x[j] -= h * slope;
            }
        }
        if options.sampler == Sampler::Ab3 {
            history.insert(0, v);
            history.truncate(2);
        }
        step_done(i + 1);
    }
    Ok(x)
}

#[cfg(any(feature = "metal", test))]
pub(crate) fn guide(
    cond: &mut [f32],
    null: &[f32],
    momentum: &mut [f32],
    scale: f32,
    midpoint: bool,
) {
    for j in 0..128 {
        let (mut norm, mut energy, mut dot) = (0f32, 0f32, 0f32);
        for i in (j..cond.len()).step_by(128) {
            let d = cond[i] - null[i] - 0.75 * momentum[i];
            norm += d * d;
            energy += cond[i] * cond[i];
            dot += d * cond[i];
        }
        let gain = (scale - 1.) * (2.5 / norm.sqrt().max(1e-12)).min(1.);
        let projection = dot / energy.max(1e-24);
        for i in (j..cond.len()).step_by(128) {
            let d = cond[i] - null[i] - 0.75 * momentum[i];
            if !midpoint {
                momentum[i] = d
            }
            cond[i] += gain * (d - projection * cond[i]);
        }
    }
}
