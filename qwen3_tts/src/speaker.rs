//! ECAPA-TDNN speaker encoder and the reference log-mel frontend.
use crate::{
    Audio, Result,
    checkpoint::Weights,
    invalid,
    json::Value,
    nn::{self, Matrix},
};

pub fn encode(weights: &Weights, config: &Value, audio: &Audio) -> Result<Vec<f32>> {
    let audio = audio.resample(24000)?;
    let mel = mel_spectrogram(&audio.samples)?.on_device(weights.metal);
    let kernels = ints(config, "enc_kernel_sizes", &[5, 3, 3, 3, 1])?;
    let dilations = ints(config, "enc_dilations", &[1, 2, 3, 4, 1])?;
    let channels = ints(config, "enc_channels", &[512, 512, 512, 512, 1536])?;
    if channels.len() != kernels.len() || channels.len() != dilations.len() || channels.len() < 3 {
        return Err(invalid("invalid speaker encoder configuration"));
    }
    let scale = config.size_or("enc_res2net_scale", 8)?;
    let mut hidden = tdnn(weights, "speaker_encoder.blocks.0", &mel, dilations[0])?;
    let mut features = Vec::new();
    for (layer, &dilation) in dilations
        .iter()
        .enumerate()
        .take(channels.len() - 1)
        .skip(1)
    {
        let prefix = format!("speaker_encoder.blocks.{layer}");
        let mut branch = tdnn(weights, &format!("{prefix}.tdnn1"), &hidden, 1)?;
        if scale == 0 || branch.cols % scale != 0 {
            return Err(invalid("invalid speaker Res2Net scale"));
        }
        let width = branch.cols / scale;
        let mut parts = Vec::new();
        for i in 0..scale {
            let mut part = branch.slice_channels(i * width, (i + 1) * width)?;
            if i > 0 {
                if i > 1 {
                    part.add(&parts[i - 1])?;
                }
                part = tdnn(
                    weights,
                    &format!("{prefix}.res2net_block.blocks.{}", i - 1),
                    &part,
                    dilation,
                )?;
            }
            parts.push(part);
        }
        branch = concatenate(&parts)?;
        branch = tdnn(weights, &format!("{prefix}.tdnn2"), &branch, 1)?;
        let (mean, _) = statistics(&branch, None, false)?;
        let mut gate = same_conv(weights, &format!("{prefix}.se_block.conv1"), &mean, 1)?;
        nn::relu(&mut gate);
        gate = same_conv(weights, &format!("{prefix}.se_block.conv2"), &gate, 1)?;
        if !nn::gpu_activation(&mut gate, 5) {
            for v in &mut gate.data {
                *v = 1. / (1. + (-*v).exp());
            }
        }
        branch.multiply(&gate)?;
        hidden.add(&branch)?;
        features.push(hidden.clone());
    }
    hidden = tdnn(
        weights,
        "speaker_encoder.mfa",
        &concatenate(&features)?,
        dilations[channels.len() - 1],
    )?;
    let (mean, std) = statistics(&hidden, None, true)?;
    let context = nn::concatenate_channels(&[hidden.clone(), mean, std])?;
    let mut attention = tdnn(weights, "speaker_encoder.asp.tdnn", &context, 1)?;
    if !nn::gpu_activation(&mut attention, 4) {
        for v in &mut attention.data {
            *v = v.tanh();
        }
    }
    attention = same_conv(weights, "speaker_encoder.asp.conv", &attention, 1)?;
    #[cfg(feature = "metal")]
    if weights.metal {
        let out = crate::metal::Buffer::allocate(attention.data.len() * 4)?;
        crate::metal::run(
            "temporal_softmax",
            &crate::metal::Params::ints(&[attention.rows, attention.cols]),
            &[attention.data.gpu()?, &out],
            [attention.cols, 1, 1],
            [256, 1, 1],
        )?;
        attention = Matrix::device(attention.rows, attention.cols, out);
    }
    if !weights.metal {
        let mut channel = vec![0.; attention.rows];
        for c in 0..attention.cols {
            for t in 0..attention.rows {
                channel[t] = attention.data[t * attention.cols + c];
            }
            nn::softmax(&mut channel);
            for t in 0..attention.rows {
                attention.data[t * attention.cols + c] = channel[t];
            }
        }
    }
    let (mean, std) = statistics(&hidden, Some(&attention), true)?;
    let statistics = nn::concatenate_channels(&[mean, std])?;
    Ok(same_conv(weights, "speaker_encoder.fc", &statistics, 1)?.into_values())
}
fn ints(config: &Value, key: &str, default: &[usize]) -> Result<Vec<usize>> {
    match config.optional(key) {
        None => Ok(default.to_vec()),
        Some(v) => v.array()?.iter().map(Value::usize).collect(),
    }
}
fn tdnn(weights: &Weights, prefix: &str, x: &Matrix, dilation: usize) -> Result<Matrix> {
    let mut y = same_conv(weights, &format!("{prefix}.conv"), x, dilation)?;
    nn::relu(&mut y);
    Ok(y)
}
fn same_conv(weights: &Weights, prefix: &str, x: &Matrix, dilation: usize) -> Result<Matrix> {
    let w = weights.get(&format!("{prefix}.weight"))?;
    if w.shape.len() != 3 || x.rows == 0 {
        return Err(invalid("speaker conv shape mismatch"));
    }
    let total = (w.shape[2] - 1) * dilation;
    let left = total / 2;
    let right = total - left;
    if left >= x.rows || right >= x.rows {
        return Err(invalid(
            "reference audio is too short for speaker encoder reflection padding",
        ));
    }
    let padded = x.pad_rows(left, right, true)?;
    nn::conv(
        &padded,
        w,
        weights.optional(&format!("{prefix}.bias")),
        1,
        dilation,
        1,
        0,
        0,
    )
}
fn concatenate(parts: &[Matrix]) -> Result<Matrix> {
    nn::concatenate_channels(parts)
}
fn statistics(x: &Matrix, weights: Option<&Matrix>, need_std: bool) -> Result<(Matrix, Matrix)> {
    #[cfg(feature = "metal")]
    if x.metal {
        use crate::metal::{Buffer, Params, run};
        let output = Buffer::allocate(x.cols * 8)?;
        run(
            "temporal_statistics",
            &Params::ints(&[
                x.rows,
                x.cols,
                usize::from(weights.is_some()),
                usize::from(need_std),
            ]),
            &[
                x.data.gpu()?,
                weights.map_or(Ok(x.data.gpu()?), |w| w.data.gpu())?,
                &output,
            ],
            [x.cols, 1, 1],
            [256, 1, 1],
        )?;
        return Ok((
            Matrix::device(1, x.cols, output.view(0, x.cols * 4)),
            Matrix::device(1, x.cols, output.view(x.cols * 4, x.cols * 4)),
        ));
    }
    let mean = if let Some(weights) = weights {
        let mut mean = vec![0.; x.cols];
        for t in 0..x.rows {
            for c in 0..x.cols {
                mean[c] += weights.data[t * x.cols + c] * x.data[t * x.cols + c];
            }
        }
        mean
    } else {
        temporal_mean(x)
    };
    let std = if need_std {
        temporal_std(x, &mean, weights)
    } else {
        vec![0.; x.cols]
    };
    Ok((Matrix::vector(mean), Matrix::vector(std)))
}
fn temporal_mean(x: &Matrix) -> Vec<f32> {
    let mut mean = vec![0.; x.cols];
    let weight = 1. / x.rows as f32;
    for row in x.data.chunks_exact(x.cols) {
        for (m, v) in mean.iter_mut().zip(row) {
            *m += v * weight;
        }
    }
    mean
}
fn temporal_std(x: &Matrix, mean: &[f32], weights: Option<&Matrix>) -> Vec<f32> {
    let mut variance = vec![0.; x.cols];
    for t in 0..x.rows {
        for c in 0..x.cols {
            variance[c] += (x.data[t * x.cols + c] - mean[c]).powi(2)
                * weights.map_or(1. / x.rows as f32, |w| w.data[t * x.cols + c]);
        }
    }
    variance.into_iter().map(|v| v.max(1e-12).sqrt()).collect()
}

fn hz_to_mel(hz: f64) -> f64 {
    if hz < 1000. {
        hz / (200. / 3.)
    } else {
        15. + (hz / 1000.).ln() / (6.4f64.ln() / 27.)
    }
}
fn mel_to_hz(mel: f64) -> f64 {
    if mel < 15. {
        mel * (200. / 3.)
    } else {
        1000. * ((mel - 15.) * (6.4f64.ln() / 27.)).exp()
    }
}
fn mel_spectrogram(samples: &[f32]) -> Result<Matrix> {
    const FFT: usize = 1024;
    const HOP: usize = 256;
    const PAD: usize = 384;
    const MELS: usize = 128;
    if samples.len() <= PAD {
        return Err(invalid(
            "speaker reference must contain more than 384 samples",
        ));
    }
    let mut padded = Vec::with_capacity(samples.len() + 2 * PAD);
    for i in (1..=PAD).rev() {
        padded.push(samples[i]);
    }
    padded.extend_from_slice(samples);
    for i in 1..=PAD {
        padded.push(samples[samples.len() - 1 - i]);
    }
    let rows = (padded.len() - FFT) / HOP + 1;
    let points: Vec<_> = (0..MELS + 2)
        .map(|i| mel_to_hz(hz_to_mel(12000.) * i as f64 / (MELS + 1) as f64))
        .collect();
    let mut filters = vec![0.; MELS * (FFT / 2 + 1)];
    for m in 0..MELS {
        for bin in 0..=FFT / 2 {
            let hz = bin as f64 * 24000. / FFT as f64;
            let lower = (hz - points[m]) / (points[m + 1] - points[m]);
            let upper = (points[m + 2] - hz) / (points[m + 2] - points[m + 1]);
            // librosa constructs float32 triangles, then applies Slaney normalization.
            filters[m * (FFT / 2 + 1) + bin] =
                (lower.min(upper).max(0.) as f32) * (2. / (points[m + 2] - points[m])) as f32;
        }
    }
    let window: Vec<_> = (0..FFT)
        .map(|i| 0.5 - 0.5 * (2. * std::f32::consts::PI * i as f32 / FFT as f32).cos())
        .collect();
    let mut result = Matrix::zeros(rows, MELS);
    let mut re = vec![0.; FFT];
    let mut im = vec![0.; FFT];
    for t in 0..rows {
        for i in 0..FFT {
            re[i] = padded[t * HOP + i] * window[i];
            im[i] = 0.;
        }
        fft(&mut re, &mut im);
        let magnitude: Vec<_> = (0..=FFT / 2)
            .map(|i| (re[i] * re[i] + im[i] * im[i] + 1e-9).sqrt())
            .collect();
        for m in 0..MELS {
            result.data[t * MELS + m] = filters[m * (FFT / 2 + 1)..(m + 1) * (FFT / 2 + 1)]
                .iter()
                .zip(&magnitude)
                .map(|(a, b)| a * b)
                .sum::<f32>()
                .max(1e-5)
                .ln();
        }
    }
    Ok(result)
}
fn fft(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let angle = -2. * std::f32::consts::PI * k as f32 / len as f32;
                let (sin, cos) = angle.sin_cos();
                let a = start + k;
                let b = a + len / 2;
                let r = re[b] * cos - im[b] * sin;
                let i = re[b] * sin + im[b] * cos;
                re[b] = re[a] - r;
                im[b] = im[a] - i;
                re[a] += r;
                im[a] += i;
            }
        }
        len *= 2;
    }
}
