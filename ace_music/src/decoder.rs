//! Latents to stereo spectra and centred, normalized inverse STFT.
use crate::gpu::{Buf, Gpu, Params};
use crate::spectral::{self, Complex};
use checkpoints::PinnedFiles;
use native::{Result, checkpoint::Weights, invalid};
use std::ffi::c_void;

pub struct Decoder(Params);
impl Decoder {
    pub fn load(g: &Gpu, files: &PinnedFiles) -> Result<Self> {
        files.file("decoder/config.json")?;
        let path = files.file("decoder/weights.safetensors")?;
        let raw = Weights::open_files(path.parent().unwrap(), ["weights.safetensors"])?;
        let mut w = Params::default();
        for key in raw.names() {
            let weight = raw.tensor(key)?;
            let input = g.upload(weight.raw_bytes())?;
            let output = g.scratch(weight.len())?;
            if key.ends_with(".weight") && key != "output_conv.weight" {
                g.run(
                    c"pack_conv",
                    weight.len() / 2,
                    &[weight.len() / weight.shape[0]],
                    &[&input, &output],
                )?;
            } else {
                g.run(c"narrow", weight.len(), &[], &[&input, &output])?;
            }
            w.tensors.insert(key.into(), output);
        }
        g.wait()?;
        Ok(Self(w))
    }
    fn chunk(&self, g: &Gpu, latent: &[f32], low: bool, trim: [usize; 2]) -> Result<Vec<f32>> {
        let w = &self.0;
        let frames = latent.len() / 128;
        let input = g.upload(unsafe { latent.align_to::<u8>().1 })?;
        let raw = g.scratch(latent.len())?;
        g.run(c"narrow", latent.len(), &[], &[&input, &raw])?;
        let snake = |x: &Buf, len, channels, freq, name: &str| -> Result<Buf> {
            let y = g.scratch(len)?;
            g.run(
                c"snake",
                len,
                &[channels, freq],
                &[
                    x,
                    &w[&format!("{name}.alpha")],
                    &w[&format!("{name}.inverse_beta")],
                    &y,
                ],
            )?;
            Ok(y)
        };
        let conv = |x: &Buf,
                    name: &str,
                    [batch, t, f, cin, cout, kt, kf, st, sf]: [usize; 9],
                    skip: Option<&Buf>|
         -> Result<Buf> {
            let pixels = batch * t * f;
            let y = g.scratch(pixels * st * sf * cout)?;
            let transposed = name.ends_with("transposed_conv");
            g.run(
                c"conv",
                pixels.div_ceil(32) * cout * st * sf,
                &[
                    t,
                    f,
                    cin,
                    cout,
                    kt,
                    kf,
                    st,
                    sf,
                    pixels,
                    transposed as usize,
                    skip.is_some() as usize,
                ],
                &[
                    x,
                    &w[&format!("{name}.weight")],
                    &w[&format!("{name}.bias")],
                    &y,
                    skip.unwrap_or(x),
                ],
            )?;
            Ok(y)
        };
        let mut x = g.scratch(frames * 8192)?;
        {
            let shortcut = conv(
                &raw,
                "bottleneck_block.shortcut",
                [1, frames, 1, 128, 8192, 1, 1, 1, 1],
                None,
            )?;
            let a = snake(&raw, latent.len(), 1, 128, "bottleneck_block.act")?;
            let h = conv(
                &a,
                "bottleneck_block.conv1",
                [1, frames, 1, 128, 8192, 1, 1, 1, 1],
                None,
            )?;
            let b = snake(&h, frames * 8192, 1, 8192, "bottleneck_block.act2")?;
            let out = conv(
                &b,
                "bottleneck_block.conv2",
                [1, frames, 1, 8192, 8192, 1, 1, 1, 1],
                Some(&shortcut),
            )?;
            g.run(c"layout_audio", frames * 8192, &[0], &[&out, &x])?;
        }
        let (mut batch, mut t, mut f, mut cin) = (1, frames, 8, 1024);
        for (i, (cout, st, sf)) in [
            (2048, 1, 1),
            (1024, 2, 2),
            (512, 2, 2),
            (512, 1, 2),
            (512, 1, 2),
            (256, 1, 4),
            (256, 1, 2),
            (128, 1, 2),
        ]
        .into_iter()
        .enumerate()
        {
            let name = if i == 0 {
                "pre_split_block".to_string()
            } else {
                format!("decoder_stream.{}", i - 1)
            };
            // At full temporal resolution the four remaining blocks
            // each reach two steps, the spectrum head three and the
            // centred ISTFT at most five. Keep 16 steps (4 latents).
            if i == 4 && trim != [0, 0] {
                let [left, right] = trim;
                let keep = t - 4 * (left + right);
                let plane = keep * f * cin;
                let cropped = g.scratch(batch * plane)?;
                for ch in 0..batch {
                    g.copy(
                        &x,
                        &cropped,
                        plane,
                        (ch * t + 4 * left) * f * cin,
                        ch * plane,
                    )?;
                }
                x = cropped;
                t = keep;
            }
            if low && i > 0 {
                let keep = [8, 12, 12, 12, 12, 16, 24][i - 1];
                if keep < f {
                    let trimmed = g.scratch(batch * t * keep * cin)?;
                    g.run(
                        c"low_bins",
                        batch * t * keep * cin,
                        &[keep * cin, f * cin],
                        &[&x, &trimmed],
                    )?;
                    x = trimmed;
                    f = keep;
                }
            }
            let pixels = batch * t * f;
            let shortcut = conv(
                &x,
                &format!("{name}.projection"),
                [batch, t, f, cin, cout, 1, 1, 1, 1],
                None,
            )?;
            let act = format!("{name}.act");
            let a = snake(&x, pixels * cin, cin, f, &act)?;
            drop(x);
            let h = conv(
                &a,
                &format!("{name}.conv1"),
                [batch, t, f, cin, cout, 3, 3, 1, 1],
                None,
            )?;
            drop(a);
            let b = snake(&h, pixels * cout, cout, f, &act)?;
            drop(h);
            let (kt, kf) = (
                if st == 1 { 3 } else { 4 },
                if sf == 1 { 3 } else { sf * 2 },
            );
            x = conv(
                &b,
                &format!("{name}.transposed_conv"),
                [batch, t, f, cout, cout, kt, kf, st, sf],
                Some(&shortcut),
            )?;
            t *= st;
            f *= sf;
            cin = cout;
            if i == 0 {
                let stereo = g.scratch(pixels * cout)?;
                g.run(c"layout_audio", pixels * cout, &[pixels], &[&x, &stereo])?;
                batch = 2;
                cin /= 2;
                x = stereo;
            }
        }
        let n = if low { 32 } else { 2048 };
        let bins = g.scratch(2 * t * n * 2)?;
        g.run(
            c"spectrum",
            2 * t * n * 32,
            &[t, f, n],
            &[&x, &w["output_conv.weight"], &w["output_conv.bias"], &bins],
        )?;
        let values = g.read(&bins, 0, 2 * t * n * 2, true)?;
        if low {
            let (l, r) = values.split_at(t * n * 2);
            let mid: Vec<_> = l
                .as_chunks::<2>()
                .0
                .iter()
                .zip(r.as_chunks::<2>().0.iter())
                .map(|(l, r)| Complex((l[0] + r[0]) * 0.5, (l[1] + r[1]) * 0.5))
                .collect();
            return spectral::inverse(&mid, n, t * 480);
        }
        istft(&values, t)
    }
    pub fn bass(&self, g: &Gpu, z: &[f32]) -> Result<Vec<f32>> {
        self.chunk(g, z, true, [0, 0])
    }
    pub fn decode(
        &self,
        g: &Gpu,
        latent: &[f32],
        mut emit: impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<()> {
        let frames = latent.len() / 128;
        // Work backwards from the 16-step margin. A stride-two block
        // needs ceil((margin + 1)/2) + 1 input rows on each side, so
        // 16 -> 10 -> 7. The pre-split block adds two. Retain ten
        // input latents, then four after both temporal upsamplers.
        // The last chunk can overlap by much more than the usual 32.
        let mut pos = 0usize;
        let mut start = 0;
        let mut previous = None;
        let total = 1 + frames.saturating_sub(128).div_ceil(96);
        let mut chunk = 0;
        while pos < frames {
            chunk += 1;
            g.progress
                .log(format_args!("Decoding audio chunk {chunk}/{total}"));
            let end = (start + 128).min(frames);
            let next = if end < frames { end - 16 } else { end };
            let lo = start.max(pos.saturating_sub(10));
            let hi = end.min(next + 10);
            let left = (pos - lo).saturating_sub(4);
            let right = (hi - next).saturating_sub(4);
            // The last feature maps are large. Don't retain scratch for
            // a different time dimension while decoding the next chunk.
            let shape = (hi - lo, hi - lo - left - right);
            if previous.replace(shape).is_some_and(|old| old != shape) {
                g.clear();
            }
            let pcm = self.chunk(g, &latent[lo * 128..hi * 128], false, [left, right])?;
            let origin = lo + left;
            emit(&pcm[(pos - origin) * 3840..(next - origin) * 3840])?;
            pos = next;
            start = (start + 96).min(frames.saturating_sub(128));
        }
        Ok(())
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
fn istft(bins: &[f32], frames: usize) -> Result<Vec<f32>> {
    const N: usize = 4096;
    let setup = unsafe { vDSP_DFT_zop_CreateSetup(std::ptr::null_mut(), N, -1) };
    if setup.is_null() {
        return Err(invalid("Cannot create inverse FFT"));
    }
    let mut re = [0.; N];
    let mut im = [0.; N];
    let mut x = [0.; N];
    let mut y = [0.; N];
    let win: [f32; N] =
        std::array::from_fn(|i| 0.5 - 0.5 * (i as f32 * std::f32::consts::TAU / N as f32).cos());
    let samples = frames * 480;
    let mut pcm = vec![0.; samples * 2];
    let mut norm = vec![0.; samples];
    for ch in 0..2 {
        for t in 0..frames {
            let z = &bins[(ch * frames + t) * N..];
            re[0] = z[0];
            for j in 1..N / 2 {
                re[j] = z[2 * j];
                im[j] = z[2 * j + 1];
                re[N - j] = re[j];
                im[N - j] = -im[j];
            }
            unsafe {
                vDSP_DFT_Execute(
                    setup,
                    re.as_ptr(),
                    im.as_ptr(),
                    x.as_mut_ptr(),
                    y.as_mut_ptr(),
                )
            };
            let center = t * 480;
            for i in center.saturating_sub(N / 2)..samples.min(center + N / 2) {
                let j = i + N / 2 - center;
                pcm[2 * i + ch] += x[j] * win[j];
                if ch == 0 {
                    norm[i] += win[j] * win[j];
                }
            }
        }
    }
    unsafe { vDSP_DFT_DestroySetup(setup) };
    for (v, n) in pcm.as_chunks_mut::<2>().0.iter_mut().zip(norm) {
        for a in v {
            *a /= n * N as f32;
        }
    }
    Ok(pcm)
}

#[test]
#[ignore = "requires cached decoder and Metal"]
fn compare_decoder() -> Result<()> {
    let g = Gpu::new()?;
    let frames = if std::env::var_os("ACE_LONG").is_some() {
        768
    } else {
        25
    };
    let cache = checkpoints::Cache::workspace(true)?;
    let files = cache.pinned_files(
        &crate::releases::RELEASE,
        std::path::Path::new(crate::releases::ID),
    )?;
    let decoder = Decoder::load(&g, &files)?;
    let x = crate::input_fixture("latent", frames * 128);
    for _ in 0..2 {
        let t = std::time::Instant::now();
        let mut y = vec![];
        decoder.decode(&g, &x, |s| {
            y.extend_from_slice(s);
            Ok(())
        })?;
        eprintln!("decoder {:?}", t.elapsed());
        crate::fixture("pcm", &y);
        assert_eq!(y.len(), frames * 3840);
        assert!(y.iter().any(|v| v.abs() > 0.0001));
    }
    Ok(())
}

#[test]
#[ignore = "requires cached decoder and Metal"]
fn cropped_decoder_matches_untrimmed_chunks() -> Result<()> {
    let g = Gpu::new()?;
    let cache = checkpoints::Cache::workspace(true)?;
    let files = cache.pinned_files(
        &crate::releases::RELEASE,
        std::path::Path::new(crate::releases::ID),
    )?;
    let decoder = Decoder::load(&g, &files)?;
    let mut rng = crate::Random::new(123);
    // Full first and middle chunks followed by a final one shifted
    // back 95 frames. Compare every sample, including both seams.
    let x: Vec<_> = (0..225 * 128).map(|_| rng.normal() * 0.3).collect();
    let mut expected = Vec::new();
    for (start, from, to) in [(0, 0, 112), (96, 112, 208), (97, 208, 225)] {
        let y = decoder.chunk(&g, &x[start * 128..(start + 128) * 128], false, [0, 0])?;
        expected.extend_from_slice(&y[(from - start) * 3840..(to - start) * 3840]);
    }
    g.clear();
    let mut offset = 0;
    decoder.decode(&g, &x, |samples| {
        assert!(samples == &expected[offset..offset + samples.len()]);
        offset += samples.len();
        Ok(())
    })?;
    assert_eq!(offset, expected.len());
    Ok(())
}
