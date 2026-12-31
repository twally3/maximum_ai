//! Stereo equivalent of resample_poly with a Kaiser window (beta 5) and zero padding.
use crate::{Result, invalid};
use std::f64::consts::PI;

fn ratio(source: u32, target: u32) -> Result<(usize, usize)> {
    if source == 0 || target == 0 {
        return Err(invalid("Invalid resampling rate"));
    }
    let (mut a, mut b) = (target, source);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    let (up, down) = ((target / a) as usize, (source / a) as usize);
    if down <= 1000 {
        return Ok((up, down));
    }
    // Match Fraction(target, source).limit_denominator(1000) on unusual rates.
    // Compare absolute errors as fractions, preferring smaller denominators on ties.
    let mut best = (0, 1);
    let mut error = up;
    for d in 1..=1000 {
        let n = (up * d + (down - 1) / 2) / down;
        let diff = (n * down).abs_diff(up * d);
        if diff * best.1 < error * d {
            best = (n, d);
            error = diff;
        }
    }
    if best.0 == 0 {
        return Err(invalid("Resampling ratio is too small"));
    }
    Ok(best)
}

fn i0(x: f64) -> f64 {
    let (mut sum, mut term) = (1., 1.);
    for n in 1..32 {
        term *= (x / (2. * n as f64)).powi(2);
        sum += term;
        if term < f64::EPSILON * sum {
            break;
        }
    }
    sum
}

fn phases(up: usize, down: usize) -> Vec<Vec<f32>> {
    let scale = up.max(down) as f64;
    let radius = 10 * up.max(down);
    let norm = i0(5.);
    let taps: Vec<_> = (0..=2 * radius)
        .map(|k| {
            let d = k as f64 - radius as f64;
            let window = i0(5. * (1. - (d / radius as f64).powi(2)).sqrt()) / norm;
            let angle = PI * (d / scale);
            let sinc = if d == 0. { 1. } else { angle.sin() / angle };
            sinc * window / scale
        })
        .collect();
    // firwin normalizes in f64. SciPy casts to the input dtype before applying gain.
    let sum = taps.iter().sum::<f64>();
    (0..up)
        .map(|p| {
            taps[p..]
                .iter()
                .step_by(up)
                .rev()
                .map(|v| (v / sum) as f32 * up as f32)
                .collect()
        })
        .collect()
}

pub(super) fn resample(samples: Vec<f32>, source: u32, target: u32) -> Result<Vec<f32>> {
    let (up, down) = ratio(source, target)?;
    if up == down || samples.is_empty() {
        return Ok(samples);
    }
    let input = samples.as_chunks::<2>().0;
    let frames = input
        .len()
        .checked_mul(up)
        .ok_or_else(|| invalid("Resampled audio is too long"))?
        .div_ceil(down);
    let mut output = Vec::new();
    output.try_reserve_exact(
        frames
            .checked_mul(2)
            .ok_or_else(|| invalid("Resampled audio is too long"))?,
    )?;
    let filters = phases(up, down);
    let delay = 10 * up.max(down);
    for k in 0..frames {
        // Start at the filter center to remove group delay. Clip the input
        // and tap slices together at the boundaries instead of padding PCM.
        let pos = k * down + delay;
        let taps = &filters[pos % up];
        let end = pos / up + 1;
        let start = end.saturating_sub(taps.len());
        let weights = &taps[taps.len().saturating_sub(end)..];
        let mut left = 0.;
        let mut right = 0.;
        for (&[l, r], &weight) in input[start..end.min(input.len())].iter().zip(weights) {
            left = l.mul_add(weight, left);
            right = r.mul_add(weight, right);
        }
        output.extend_from_slice(&[left, right]);
    }
    Ok(output)
}
