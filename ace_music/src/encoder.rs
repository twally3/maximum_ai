//! MS2 stereo analysis, the bass residual and the Flash audio projection.
use crate::{
    decoder::Decoder,
    gpu::Gpu,
    spectral::{Complex, stft},
    *,
};
use native::{checkpoint::Weights, tensor::gemm_cpu};
use std::{collections::HashMap, path::Path};

pub(crate) fn assets(
    spec: &'static checkpoints::Spec,
    offline: bool,
) -> Result<checkpoints::PinnedFiles<'static>> {
    let files = checkpoints::Cache::workspace(offline)?.pinned_files(spec, Path::new(spec.id))?;
    for (file, _) in spec.files {
        if !file.ends_with(".safetensors") {
            files.file(file)?;
        }
    }
    Ok(files)
}
pub(crate) fn weights(files: &checkpoints::PinnedFiles, name: &str) -> Result<Weights> {
    let path = files.file(name)?;
    Weights::open_files(path.parent().unwrap(), [name])
}

struct Param {
    data: Vec<f32>,
    shape: Vec<usize>,
}
pub struct Network(HashMap<String, Param>);
impl std::ops::Index<&str> for Network {
    type Output = [f32];
    fn index(&self, key: &str) -> &[f32] {
        &self.0[key].data
    }
}
fn silu(x: f32) -> f32 {
    x / (1. + (-x).exp())
}
impl Network {
    pub fn load(w: &Weights) -> Result<Self> {
        let mut params = HashMap::new();
        for name in w.names() {
            let v = w.tensor(name)?;
            let mut data = v.values();
            // Reorder each convolution once from OIHW to OHWI.
            if v.shape.len() >= 3 && v.shape[1] > 1 {
                let channels = v.shape[1];
                let area = v.shape[2..].iter().product::<usize>();
                let mut output = vec![0.; data.len()];
                for (src, dst) in data
                    .chunks_exact(area * channels)
                    .zip(output.chunks_exact_mut(area * channels))
                {
                    for c in 0..channels {
                        for i in 0..area {
                            dst[i * channels + c] = src[c * area + i];
                        }
                    }
                }
                data = output;
            }
            params.insert(
                name.to_owned(),
                Param {
                    data,
                    shape: v.shape,
                },
            );
        }
        Ok(Self(params))
    }
    fn linear(&self, name: &str, x: &[f32]) -> Vec<f32> {
        let w = &self[&format!("{name}.weight")];
        let b = &self[&format!("{name}.bias")];
        let n = b.len();
        let k = w.len() / n;
        let m = x.len() / k;
        let mut y = b.repeat(m);
        gemm_cpu(x, w, &mut y, m, n, k, true, k, k, n, 1.);
        y
    }
    fn norm(&self, name: &str, x: &mut [f32], groups: bool) {
        let w = &self[&format!("{name}.weight")];
        let b = &self[&format!("{name}.bias")];
        let c = w.len();
        let rows = if groups { x.len() / c } else { 1 };
        let width = if groups { c / 8 } else { c };
        for batch in x.chunks_exact_mut(c * rows) {
            for start in (0..c).step_by(width) {
                let mut sum = 0.;
                let mut square = 0.;
                for row in batch.chunks_exact(c) {
                    for &v in &row[start..start + width] {
                        sum += v as f64;
                        square += (v as f64).powi(2);
                    }
                }
                let n = (width * rows) as f64;
                let mean = sum / n;
                let inv = (square / n - mean * mean + 1e-5).sqrt().recip() as f32;
                for row in batch.chunks_exact_mut(c) {
                    for i in start..start + width {
                        let y = (row[i] - mean as f32) * inv * w[i] + b[i];
                        row[i] = if groups { silu(y) } else { y };
                    }
                }
            }
        }
    }
    // Tile the unfolded image so the scratch size is independent of duration.
    fn conv(&self, name: &str, x: &[f32], freq: usize, st: usize, sf: usize) -> Vec<f32> {
        let param = &self.0[&format!("{name}.weight")];
        let shape = &param.shape;
        let (n, c, h, w) = (
            shape[0],
            shape[1],
            shape[2],
            shape.get(3).copied().unwrap_or(1),
        );
        let time = x.len() / freq / c;
        let of = freq / sf;
        let pixels = time / st * of;
        let k = c * h * w;
        let mut y = self[&format!("{name}.bias")].repeat(pixels);
        let mut tile = vec![0.; k * pixels.min(512)];
        for (block, output) in y.chunks_mut(n * 512).enumerate() {
            let count = output.len() / n;
            for (i, row) in tile.chunks_exact_mut(k).take(count).enumerate() {
                let p = i + block * 512;
                for u in 0..h {
                    let ti = (p / of * st + u).wrapping_sub(usize::from(h > 1));
                    for v in 0..w {
                        let fi = (p % of * sf + v).wrapping_sub(usize::from(w > 1));
                        let dst = &mut row[(u * w + v) * c..][..c];
                        if ti < time && fi < freq {
                            dst.copy_from_slice(&x[(ti * freq + fi) * c..][..c]);
                        } else {
                            dst.fill(0.);
                        }
                    }
                }
            }
            gemm_cpu(&tile, &param.data, output, count, n, k, true, k, k, n, 1.);
        }
        y
    }
    fn time_block(&self, name: &str, x: &mut [f32], dilation: usize) {
        let mut h = x.to_vec();
        self.norm(&format!("{name}.pre"), &mut h, false);
        let expanded = self.linear(&format!("{name}.expand"), &h);
        let frames = x.len() / 640;
        let w = &self[&format!("{name}.conv.weight")];
        let b = &self[&format!("{name}.conv.bias")];
        let mut gated = b.repeat(frames);
        for (i, row) in gated.as_chunks_mut::<1280>().0.iter_mut().enumerate() {
            for j in 0..5 {
                let t = (i + j * dilation).wrapping_sub(2 * dilation);
                if t < frames {
                    for (k, v) in row.iter_mut().enumerate() {
                        *v += w[k * 5 + j] * expanded[t * 2560 + k];
                    }
                }
            }
            for (k, v) in row.iter_mut().enumerate() {
                *v = silu(*v) * expanded[i * 2560 + 1280 + k];
            }
        }
        add(x, &self.linear(&format!("{name}.out"), &gated));
    }
    fn trunk(&self, mid: &[Complex], side: &[Complex], frames: usize) -> Vec<f32> {
        let mut low = Vec::with_capacity(frames * 512);
        let mut wide = vec![0.; frames * 8192];
        let mut h = Vec::with_capacity(frames * 4 * 2048 * 12);
        for i in 0..frames * 4 * 2048 {
            let time = i / 2048;
            let mut unit = [Complex::default(); 2];
            let mut mag = [0.; 2];
            for (ch, spec) in [mid, side].iter().enumerate() {
                let x = spec[i];
                mag[ch] = x.norm();
                let energy = mag[ch] + 1e-4;
                let comp = x.scale(energy.powf(-0.7));
                if ch == 0 && i % 2048 < 64 {
                    low.extend(comp.parts());
                }
                unit[ch] = x.scale(1. / energy);
                let old = if time == 0 {
                    Complex::default()
                } else {
                    spec[i - 2048].unit(1e-4)
                };
                h.extend(comp.parts());
                h.extend(unit[ch].advance(old).parts());
                wide[time / 4 * 8192 + ch * 4096 + time % 4 * 1024 + i % 2048 / 2] +=
                    energy.powf(0.3) * 0.5;
            }
            h.extend(unit[1].advance(unit[0]).parts());
            h.push(((mag[1] + 1e-4) / (mag[0] + 1e-4)).ln() * 0.25);
            h.push(mag[1] / (mag[0] + mag[1] + 1e-4));
        }
        let mut freq = 512;
        for (prefix, st, sf) in [
            ("joint.0", 1, 4),
            ("joint.1", 1, 4),
            ("fuse.0", 2, 2),
            ("fuse.1", 2, 2),
        ] {
            h = self.conv(&format!("{prefix}.down"), &h, freq, st, sf);
            freq /= sf;
            let mut y = h.clone();
            self.norm(&format!("{prefix}.local.0"), &mut y, true);
            y = self.conv(&format!("{prefix}.local.2"), &y, freq, 1, 1);
            self.norm(&format!("{prefix}.local.3"), &mut y, true);
            add(&mut h, &self.linear(&format!("{prefix}.local.5"), &y));
        }
        let mut flat = vec![0.; h.len()];
        for (src, dst) in h
            .as_chunks::<2048>()
            .0
            .iter()
            .zip(flat.as_chunks_mut::<2048>().0.iter_mut())
        {
            for i in 0..2048 {
                dst[i] = src[(i % 8) * 256 + i / 8];
            }
        }
        self.norm("proj.0", &mut flat, false);
        h = self.linear("proj.1", &flat);
        add(&mut h, &self.linear("low", &low));
        self.norm("wide.0", &mut wide, false);
        add(&mut h, &self.linear("wide.1", &wide));
        for seq in ["seq", "seq2"] {
            for (i, dilation) in [1, 2, 4, 1, 2, 4].into_iter().enumerate() {
                self.time_block(&format!("{seq}.{i}"), &mut h, dilation);
            }
        }
        self.norm("head.0", &mut h, false);
        let mut z = self.linear("head.1", &h);
        for (i, v) in z.iter_mut().enumerate() {
            *v = self["mean"][i % 128] + *v * self["std"][i % 128];
        }
        z
    }
    fn forward(&self, g: &Gpu, decoder: &Decoder, audio: &[f32]) -> Result<Vec<f32>> {
        let (mid, side) = mid_side(audio);
        let t = mid.len() / 1920;
        let s = stft(&mid, 4096, 480, 2048, false)?;
        let mut z = self.trunk(&s, &stft(&side, 4096, 480, 2048, false)?, t);
        let bass = decoder.bass(g, &z)?;
        let p = stft(&bass, 4096, 480, 16, false)?;
        let mut feat = Vec::with_capacity(t * 960);
        let coarse = stft(&mid, 16384, 1920, 32, false)?;
        let fine = stft(&mid, 2048, 120, 7, false)?;
        for frame in 0..t {
            feat.extend((0..128).map(|i| (z[frame * 128 + i] - self["mean"][i]) / self["std"][i]));
            let bins = || (4 * frame..4 * frame + 4).flat_map(|j| (0..16).map(move |i| (j, i)));
            for (j, i) in bins() {
                let x = s[2048 * j + i];
                feat.extend(x.scale((x.norm() + 1e-4).powf(-0.7)).parts());
            }
            for (spec, width, count, eps, gain) in
                [(&coarse, 32, 1, 2., 3.), (&fine, 7, 16, 1e-3, 1.)]
            {
                for j in frame * count..(frame + 1) * count {
                    for i in 0..width {
                        let x = spec[j * width + i];
                        feat.extend(x.scale((x.norm() + 1e-4).powf(-0.7)).parts());
                    }
                    for i in 0..width {
                        let x = spec[j * width + i];
                        let prev = if j > 0 {
                            spec[(j - 1) * width + i].unit(eps)
                        } else {
                            Complex::default()
                        };
                        feat.extend(x.unit(eps).advance(prev).scale(gain).parts());
                    }
                }
            }
            for (j, i) in bins() {
                let a = s[j * 2048 + i];
                let b = p[j * 16 + i];
                feat.extend(
                    Complex(a.0 - b.0, a.1 - b.1)
                        .scale(2. * (1. + a.norm() + b.norm()).powf(-0.65))
                        .parts(),
                );
            }
        }
        for i in [0, 2, 4] {
            feat = self.conv(&format!("bass_patch.{i}"), &feat, 1, 1, 1);
            if i < 4 {
                feat.iter_mut().for_each(|x| *x = silu(*x));
            }
        }
        for (i, v) in feat.iter_mut().enumerate() {
            *v *= self["std"][i % 128];
        }
        let mut sub = vec![0.; t * 16];
        gemm_cpu(
            &feat,
            &self["subspace"],
            &mut sub,
            t,
            16,
            128,
            false,
            128,
            16,
            16,
            0.,
        );
        gemm_cpu(
            &sub,
            &self["subspace"],
            &mut z,
            t,
            128,
            16,
            true,
            16,
            16,
            128,
            1.,
        );
        validate_latent(&z)?;
        Ok(z)
    }
    pub fn encode(&self, g: &Gpu, decoder: &Decoder, pcm: &[f32]) -> Result<Vec<f32>> {
        let frames = pcm.len().div_ceil(3840);
        let mut result = Vec::with_capacity(frames * 128);
        for start in (0..frames).step_by(96) {
            let left = start.saturating_sub(16);
            let end = (start + 96).min(frames);
            let right = (end + 16).min(frames);
            let mut block = pcm[left * 3840..(right * 3840).min(pcm.len())].to_vec();
            block.resize((right - left) * 3840, 0.);
            let z = self.forward(g, decoder, &block)?;
            result.extend_from_slice(&z[(start - left) * 128..(end - left) * 128]);
        }
        Ok(result)
    }
    pub fn project(&self, z: &[f32]) -> Vec<f32> {
        let mut h = z
            .iter()
            .enumerate()
            .map(|(i, x)| (*x - self["mean"][i % 128]) / self["std"][i % 128])
            .collect::<Vec<_>>();
        for i in [0, 2, 4] {
            if i != 0 {
                for x in &mut h {
                    *x *= 0.5 * (1. + unsafe { erff(*x * std::f32::consts::FRAC_1_SQRT_2) });
                }
            }
            h = self.linear(&format!("net.{i}"), &h);
        }
        h
    }
}
unsafe extern "C" {
    fn erff(x: f32) -> f32;
}
pub fn mid_side(pcm: &[f32]) -> (Vec<f32>, Vec<f32>) {
    pcm.as_chunks::<2>()
        .0
        .iter()
        .map(|v| ((v[0] + v[1]) * 0.5, (v[0] - v[1]) * 0.5))
        .unzip()
}
fn add(x: &mut [f32], y: &[f32]) {
    assert_eq!(x.len(), y.len());
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}
