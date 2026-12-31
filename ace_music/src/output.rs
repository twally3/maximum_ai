//! 48 kHz listening export. The model API itself returns raw decoder samples.
use native::{Result, invalid, tensor::Tensor};
use std::{
    fs,
    io::{BufWriter, Write},
    path::Path,
};
pub const RATE: usize = 48000;

// BS.1770 K-weighting, overlapping 400 ms windows and two-stage gating.
fn gain(pcm: &[f32]) -> f32 {
    let filters = [
        [
            1.53512485958697,
            -2.69169618940638,
            1.19839281085285,
            -1.69065929318241,
            0.73248077421585,
        ],
        [1., -2., 1., -1.99004745483398, 0.99007225036621],
    ];
    let mut state = [[[0f64; 2]; 2]; 2];
    let mut hops = Vec::new();
    for hop in pcm.chunks(9600) {
        if pcm.len() >= 38400 && hop.len() < 9600 {
            break;
        }
        let mut energy = 0.;
        for (i, &sample) in hop.iter().enumerate() {
            let mut x = sample as f64;
            for (s, f) in state[i % 2].iter_mut().zip(filters) {
                let v = f[0] * x + s[0];
                s[0] = f[1] * x - f[3] * v + s[1];
                s[1] = f[2] * x - f[4] * v;
                x = v;
            }
            energy += x * x;
        }
        hops.push(energy / 4800.);
    }
    hops.resize(4.max(hops.len()), 0.);
    let mut blocks: Vec<_> = hops
        .windows(4)
        .map(|v| v.iter().sum::<f64>() / 4.)
        .filter(|&e| e > 10f64.powf((-70. + 0.691) / 10.))
        .collect();
    if blocks.is_empty() {
        return 1.;
    }
    let gate = blocks.iter().sum::<f64>() * 0.1 / blocks.len() as f64;
    blocks.retain(|&v| v >= gate);
    let db = -0.691 + 10. * (blocks.iter().sum::<f64>() / blocks.len() as f64).log10();
    10f64.powf((-16. - db) / 20.) as f32
}

// Four polyphase filters upsample to 192 kHz and filter the soft knee back
// down. Pad once per block with the original samples across both seams.
fn listening(pcm: &[f32], scale: f32) -> Vec<f32> {
    let knee = 10f32.powf(-2. / 20.);
    let cap = 10f32.powf(-0.01 / 20.);
    let room = cap - knee;
    let mut kernel = [[0f32; 69]; 4];
    for j in -135i32..=135 {
        let t = j as f64 * 0.95 / 4.;
        let x = t * std::f64::consts::PI;
        let sinc = if j == 0 { 1. } else { x.sin() / x };
        kernel[j.rem_euclid(4) as usize][(34 - j.div_euclid(4)) as usize] =
            (sinc * (x / 64.).cos().powi(2) * 0.95) as f32;
    }
    let mut out = vec![0.; pcm.len()];
    for (block, dst) in out.chunks_mut(RATE * 2).enumerate() {
        let first = block * RATE;
        for ch in 0..2 {
            let mut data = vec![0f32; dst.len() / 2 + 136];
            for (j, v) in data.iter_mut().enumerate() {
                if let Some(i) = (first + j).checked_sub(68)
                    && i < pcm.len() / 2
                {
                    *v = pcm[i * 2 + ch] * scale
                }
            }
            let mut high = vec![0f32; dst.len() / 2 + 68];
            let mut down = vec![0f32; dst.len() / 2];
            for phase in &kernel {
                filter(&data, phase, &mut high);
                for sample in &mut high {
                    if sample.abs() > knee {
                        *sample =
                            sample.signum() * (cap - room * (-(sample.abs() - knee) / room).exp());
                    }
                }
                let mut reversed = *phase;
                reversed.reverse();
                filter(&high, &reversed, &mut down);
                for (frame, &value) in dst.as_chunks_mut::<2>().0.iter_mut().zip(&down) {
                    frame[ch] += value * 0.25;
                }
            }
        }
    }
    for v in &mut out {
        *v = v.clamp(-1., 1.)
    }
    out
}

// Process adjacent outputs together. Each lane keeps the scalar
// summation order, including the last tap after the reduction.
fn filter(x: &[f32], w: &[f32; 69], dst: &mut [f32]) {
    const N: usize = 16;
    let (blocks, tail) = dst.as_chunks_mut::<N>();
    for (at, out) in blocks.iter_mut().enumerate() {
        let input = &x[at * N..at * N + 68 + N];
        let mut sums = [[0.; N]; 4];
        for i in 0..68 {
            for j in 0..N {
                sums[i % 4][j] += input[i + j] * w[i];
            }
        }
        for j in 0..N {
            out[j] = sums[0][j] + sums[1][j] + sums[2][j] + sums[3][j] + input[68 + j] * w[68];
        }
    }
    for (i, out) in tail.iter_mut().enumerate() {
        let input = &x[blocks.len() * N + i..];
        let mut sums = [0.; 4];
        for k in 0..68 {
            sums[k % 4] += input[k] * w[k];
        }
        *out = sums.iter().sum::<f32>() + input[68] * w[68];
    }
}
pub fn save_audio(path: impl AsRef<Path>, audio: &Tensor, normalize: bool) -> Result<()> {
    save_audio_with_gain(path, audio, normalize).map(|_| ())
}

/// Save a mastered or raw track and return its linear listening gain.
pub fn save_audio_with_gain(
    path: impl AsRef<Path>,
    audio: &Tensor,
    normalize: bool,
) -> Result<f32> {
    if audio.cols != 2
        || audio.rows == 0
        || audio.rows.checked_mul(2) != Some(audio.data.len())
        || !audio.finite()
    {
        return Err(invalid("Expected finite 48 kHz stereo audio"));
    }
    let path = path.as_ref();
    let extension = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if !matches!(extension.as_str(), "flac" | "wav" | "m4a") {
        return Err(invalid("Output must end in .wav, .flac or .m4a"));
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let scale = if normalize { gain(&audio.data) } else { 1. };
    let processed;
    let audio = if normalize {
        processed = Tensor::from_vec(audio.rows, 2, listening(&audio.data, scale))?;
        &processed
    } else {
        audio
    };
    // Publish only a complete recording. Concurrent sessions never share a temporary file.
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let temp = path.with_file_name(format!(
        ".ace-{}-{}.tmp",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let file = fs::File::create_new(&temp)?;
    let result = match extension.as_str() {
        "wav" => write_wav(file, audio),
        _ => {
            drop(file);
            if extension == "m4a" {
                native::audio::save_m4a(&temp, audio, RATE)
            } else {
                native::audio::save_flac(&temp, audio, RATE)
            }
        }
    }
    .and_then(|()| Ok(fs::rename(&temp, path)?));
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result.map(|()| scale)
}
fn write_wav(file: fs::File, audio: &Tensor) -> Result<()> {
    let bytes = u32::try_from(audio.data.len() * 3)?;
    let mut f = BufWriter::new(file);
    f.write_all(b"RIFF")?;
    f.write_all(&(36 + bytes).to_le_bytes())?;
    f.write_all(b"WAVEfmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?;
    f.write_all(&2u16.to_le_bytes())?;
    f.write_all(&(RATE as u32).to_le_bytes())?;
    f.write_all(&(RATE as u32 * 6).to_le_bytes())?;
    f.write_all(&6u16.to_le_bytes())?;
    f.write_all(&24u16.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&bytes.to_le_bytes())?;
    for &sample in &audio.data {
        let value = (sample * 8388608.)
            .round_ties_even()
            .clamp(-8388608., 8388607.) as i32;
        f.write_all(&value.to_le_bytes()[..3])?;
    }
    f.flush()?;
    Ok(())
}

#[test]
fn polyphase_matches_scalar_taps() {
    let taps: [f32; 69] = std::array::from_fn(|i| (0.23 * i as f32).cos());
    for n in [1, 15, 16, 17, 68, 48000] {
        let input: Vec<_> = (0..n + 68).map(|i| (0.31 * i as f32).sin()).collect();
        let mut output = vec![0.; n];
        filter(&input, &taps, &mut output);
        for (row, &actual) in input.windows(69).zip(&output) {
            let mut sums = [0.; 4];
            for k in 0..68 {
                sums[k % 4] += row[k] * taps[k];
            }
            assert_eq!(actual, sums.iter().sum::<f32>() + row[68] * taps[68]);
        }
    }
}
