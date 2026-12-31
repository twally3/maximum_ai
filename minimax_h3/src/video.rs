use crate::model::Vae;
use crate::{
    dit,
    gpu::{self, Tensor, fp},
    image::Image,
    math::{Noise, Stats},
    weights::Weights,
};
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];
#[cfg(h3_cuda)]
#[path = "cuda/stitch.rs"]
mod stitch;

// Tile coordinates in latent units. Spread overlap slack over the seams.
fn tiles(size: usize) -> Vec<usize> {
    if size <= 16 {
        return vec![0];
    }
    let gaps = (size - 16).div_ceil(12);
    (0..=gaps).map(|i| i * (size - 16) / gaps).collect()
}
fn tiled(
    h: usize,
    w: usize,
    n: usize,
    scale: usize,
    mut run: impl FnMut(usize, usize, usize, usize) -> Vec<f32>,
) -> Vec<f32> {
    let (ys, xs) = (tiles(h), tiles(w));
    let (th, tw) = (h.min(16), w.min(16));
    let (a, b) = (th * scale, tw * scale);
    let mut out = vec![0.; n * h * w * scale * scale];
    let mut prev: Vec<Vec<f32>> = vec![];
    for (i, &y) in ys.iter().enumerate() {
        let mut line: Vec<Vec<f32>> = vec![];
        for (j, &x) in xs.iter().enumerate() {
            let tile = run(y, x, th, tw);
            assert_eq!(tile.len(), n * a * b);
            let dy = if i == 0 { a } else { (y - ys[i - 1]) * scale };
            let dx = if j == 0 { b } else { (x - xs[j - 1]) * scale };
            let blend = |old: f32, new: f32, t: usize, len: usize| {
                let f = t as f32 / len as f32;
                old * (1. - f) + new * f
            };
            for v in 0..a {
                for u in 0..b {
                    let pos = ((y * scale + v) * w * scale + x * scale + u) * n;
                    let q = (v * b + u) * n;
                    for k in 0..n {
                        let mut z = tile[q + k];
                        if v + dy < a {
                            z = blend(prev[j][q + k + dy * b * n], z, v, a - dy);
                        }
                        if u + dx < b {
                            z = blend(line[j - 1][q + k + dx * n], z, u, b - dx);
                        }
                        out[pos + k] = z;
                    }
                }
            }
            line.push(tile);
        }
        prev = line;
    }
    out
}
fn conv(
    w: &Weights,
    x: &Tensor,
    name: &str,
    h: usize,
    width: usize,
    s: usize,
    st: usize,
) -> Tensor {
    let f = w.get(&format!("{name}.weight"));
    let bias = w.get(&format!("{name}.bias"));
    let frames = x.n / h / width;
    assert_eq!(f.d, x.d * 27);
    let kt = if frames == 1 { 1 } else { 3 };
    let filter = if kt == 1 {
        let last = Tensor::new(f.n, f.d / 3);
        gpu::map(
            "final_plane",
            &[f, &last],
            &[last.n * last.d],
            last.n * last.d,
        );
        last
    } else {
        f.clone()
    };
    let out = Tensor::new(frames.div_ceil(st) * (h / s) * (width / s), filter.n);
    let chunk = (32 * 1024 * 1024usize / filter.d)
        .next_power_of_two()
        .min(out.n);
    for start in (0..out.n).step_by(chunk) {
        let col = Tensor::new(chunk.min(out.n - start), filter.d);
        let len = col.n * col.d;
        gpu::map(
            "voxels",
            &[x, &col],
            &[len, h, width, x.d, s, st, kt, start],
            len,
        );
        col.linear(&filter, Some(bias))
            .copy_to(0, &out, start, col.n);
    }
    gpu::submit();
    out
}
fn encode_tile(
    w: &Weights,
    frames: &[&Image],
    y: usize,
    x: usize,
    mut h: usize,
    mut width: usize,
) -> Vec<f32> {
    let mut data = Vec::with_capacity(frames.len() * h * width * 3);
    for img in frames {
        for r in y..y + h {
            for p in img.pixels[(r * img.w + x) * 4..][..width * 4]
                .as_chunks::<4>()
                .0
            {
                for c in 0..3 {
                    data.push(((p[c] as f32 + 255. - p[3] as f32) / 255. - MEAN[c]) / STD[c]);
                }
            }
        }
    }
    let mut z = conv(
        w,
        &Tensor::floats(&data, 3),
        "encoder.conv_in",
        h,
        width,
        1,
        1,
    );
    let norm = |x: &Tensor, k: &str, area: usize| {
        let y = x.like();
        let a = w.get(&format!("{k}.weight"));
        let b = w.get(&format!("{k}.bias"));
        assert_eq!((a.n, b.n), (x.d, x.d));
        gpu::run(
            "group_silu",
            &[x, a, b, &y],
            &[x.d / 32, area],
            x.n / area * 32,
            1,
            256,
        );
        y
    };
    for i in 0..6 {
        let p = format!("encoder.down_blocks.{i}");
        for j in 0..2 {
            let base = format!("{p}.resnets.{j}");
            let mut v = z.clone();
            for k in 1..=2 {
                v = norm(&v, &format!("{base}.norm{k}"), h * width);
                v = conv(w, &v, &format!("{base}.conv{k}"), h, width, 1, 1);
            }
            if z.d != v.d {
                z = w.linear(&z, &format!("{base}.conv_shortcut"));
            }
            z = z.add(&v);
        }
        if i < 4 {
            z = conv(
                w,
                &z,
                &format!("{p}.downsamplers.0.conv"),
                h,
                width,
                2,
                if i == 1 || i == 2 { 2 } else { 1 },
            );
            h /= 2;
            width /= 2;
        }
        gpu::trim();
    }
    z = norm(&z, "encoder.norm_out", h * width);
    z = conv(w, &z, "encoder.conv_out", h, width, 1, 1);
    let moments = w.linear(&z, "quant_conv").read();
    // Pixel-major outer dimension lets the tiler handle all frames at once.
    let area = h * width;
    (0..moments.len())
        .map(|i| {
            let t = i / 48 % (z.n / area);
            fp(moments[(t * area + i / 48 / (z.n / area)) * 48 + i % 48])
        })
        .collect()
}
pub fn encode(dir: &Vae, images: &[Image], rng: &mut Noise) -> Vec<f32> {
    let w = Weights::open(&dir.shards);
    let stats = Stats::load(&dir.config);
    let (h, width) = (images[0].h / 16, images[0].w / 16);
    let mut z = vec![];
    let mut posterior = Noise(42);
    for chunk in images.chunks(17) {
        let nt = if images.len() == 1 { 1 } else { 5 };
        let frames: Vec<_> = (0..if nt == 1 { 1 } else { 17 })
            .map(|i| &chunk[i.min(chunk.len() - 1)])
            .collect();
        let moments = tiled(h, width, nt * 48, 1, |y, x, a, b| {
            encode_tile(&w, &frames, y * 16, x * 16, a * 16, b * 16)
        });
        for t in 0..nt {
            for y in (0..h).step_by(2) {
                for x in (0..width).step_by(2) {
                    for c in 0..24 {
                        for k in 0..4 {
                            let idx = (((y + k / 2) * width + x + k % 2) * nt + t) * 48 + c;
                            let sample = moments[idx]
                                + posterior.normal()
                                    * (0.5 * moments[idx + 24].clamp(-30., 20.)).exp();
                            z.push(stats.normalize(sample, c));
                        }
                    }
                }
            }
        }
    }
    if images.len() > 1 {
        z.truncate(z.len() - 3 * h * width * 24);
    }
    for v in &mut z {
        *v = 0.999 * *v + (1. - 0.999) * rng.normal();
    }
    z
}
// The decoder always works on seven-latent tiles of the same shape.
// Share the rotation table and fixed normalization weights across tiles.
fn decode_patches(w: &Weights, data: &[f32], cs: &Tensor, unit: &Tensor, zero: &Tensor) -> Tensor {
    let batch = data.len() / (24 * (cs.n - 5));
    let n = cs.n - 5;
    let z = w.linear(&Tensor::floats(data, 24), "post_quant_conv");
    let projected = w.linear(&z, "decoder.proj_in");
    let mut x = Tensor::new(batch * (n + 5), 2048);
    let registers = w.get("decoder.register_tokens").view(2048);
    for i in 0..batch {
        let offset = i * (n + 5);
        projected.copy_to(i * n, &x, offset, n);
        registers.copy_to(0, &x, offset + n, 4);
        zero.copy_to(0, &x, offset + n + 4, 1);
    }
    for i in 0..36 {
        x = dit::block(
            w,
            &x,
            &format!("decoder.transformer_blocks.{i}"),
            Some(cs),
            None,
            Some(dit::Decoder { unit, batch }),
        );
        if i % 4 == 3 {
            gpu::submit();
        }
    }
    let x = x.layer_h3(
        w.get("decoder.norm_out.weight"),
        w.get("decoder.norm_out.bias"),
    );
    w.linear(&x, "decoder.proj_out")
}

fn unpack(patches: &[u16], h: usize, width: usize) -> Vec<f32> {
    let mut pixels = vec![0.; h * width * 256 * 22 * 3];
    for (p, dst) in pixels.as_chunks_mut::<66>().0.iter_mut().enumerate() {
        let (y, x) = (p / (width * 16), p % (width * 16));
        for t in 0..22 {
            let frame = t + if t < 17 { 3 } else { 6 };
            let row = (frame / 4 * h + y / 16) * width + x / 16;
            for c in 0..3 {
                let idx = ((row * 3 + c) * 4 + frame % 4) * 256 + y % 16 * 16 + x % 16;
                dst[t * 3 + c] = fp(patches[idx]);
            }
        }
    }
    pixels
}
pub fn decode(dir: &Vae, latents: &[f32], target: &dit::Target) -> Vec<u8> {
    let w = Weights::open(&dir.shards);
    #[cfg(h3_cuda)]
    w.prefetch_decoder();
    let stats = Stats::load(&dir.config);
    let [h, width] = target.grid.map(|v| v * 2);
    let (a, b) = (h.min(16), width.min(16));
    let n = a * b * 7;
    let cs = Tensor::phases(n + 5, 48, |i, j| {
        if i >= n {
            return 0.;
        }
        let (pos, size) = [(i / b / a, 7), (i / b % a, a), (i % b, b)][j / 8];
        let coord = 2. * (pos as f32 + 0.5) / size as f32 - 1.;
        std::f32::consts::TAU * coord * 100f32.powf(-((j % 8) as f32) / 8.)
    });
    let unit = Tensor::floats(&[1.; 64], 64);
    let zero = Tensor::floats(&[0.; 2048], 2048);
    let xs = tiles(width);
    let positions: Vec<_> = tiles(h)
        .into_iter()
        .flat_map(|y| xs.iter().map(move |&x| (y, x)))
        .collect();
    let decode = |i: usize, batch: &[(usize, usize)]| {
        let mut z = Vec::with_capacity(batch.len() * n * 24);
        for &(y, x) in batch {
            for t in i * 5..i * 5 + 7 {
                for r in y..y + a {
                    for col in x..x + b {
                        let patch = (t * h / 2 + r / 2) * (width / 2) + col / 2;
                        for c in 0..24 {
                            z.push(
                                stats.restore(latents[patch * 96 + 4 * c + r % 2 * 2 + col % 2], c),
                            );
                        }
                    }
                }
            }
        }
        decode_patches(&w, &z, &cs, &unit, &zero)
    };
    #[cfg(h3_cuda)]
    if let Some(pixels) = stitch::decode(target, &positions, decode) {
        return pixels;
    }
    // Only owned CPU data crosses threads. Bound the queue to one tile so
    // that stitching can overlap Metal without retaining the whole movie.
    std::thread::scope(|scope| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<u16>>(1);
        let output = scope.spawn(move || assemble(target, rx));
        for i in 0..target.frames / 17 {
            for pair in positions.chunks(2) {
                let mut patches = decode(i, pair).read();
                let second = (pair.len() == 2).then(|| patches.split_off(patches.len() / 2));
                tx.send(patches).unwrap();
                if let Some(next) = second {
                    tx.send(next).unwrap();
                }
            }
        }
        drop(tx);
        output.join().unwrap()
    })
}

fn assemble(target: &dit::Target, patches: std::sync::mpsc::Receiver<Vec<u16>>) -> Vec<u8> {
    let [h, width] = target.grid.map(|v| v * 2);
    let area = h * width * 256;
    let mut out = vec![0; area * target.frames * 4];
    let mut tail = vec![0.; area * 15];
    for i in 0..target.frames / 17 {
        let pixels = tiled(h, width, 66, 16, |_, _, a, b| {
            unpack(&patches.recv().unwrap(), a, b)
        });
        for (p, row) in pixels.as_chunks::<66>().0.iter().enumerate() {
            for t in 0..22 {
                let pos = ((17 * i + t) * area + p) * 4;
                for c in 0..3 {
                    let mut v = row[3 * t + c];
                    if t < 5 && i > 0 {
                        let a = t as f32 / 5.;
                        v = tail[p * 15 + 3 * t + c] * (1. - a) + v * a;
                    }
                    if t >= 17 {
                        tail[p * 15 + 3 * (t - 17) + c] = v;
                    }
                    assert!(v.is_finite(), "invalid VAE output");
                    out[pos + 2 - c] = ((v * STD[c] + MEAN[c]) * 255.).round() as u8;
                }
                out[pos + 3] = 255;
            }
        }
        eprintln!("Decoded chunk {}/{}", i + 1, target.frames / 17);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires a GPU and H3 video VAE"]
    fn decoder_tiles_are_independent() {
        let _pool = crate::Pool::new();
        let _dev = gpu::init();
        let w = Weights::open(
            &crate::model::vae(&crate::model::cached(), "vae")
                .unwrap()
                .shards,
        );
        let n = 7 * 4 * 6;
        let cs = Tensor::phases(
            n + 5,
            48,
            |i, j| {
                if i < n { (i + j) as f32 * 0.03125 } else { 0. }
            },
        );
        let unit = Tensor::floats(&[1.; 64], 64);
        let zero = Tensor::floats(&[0.; 2048], 2048);
        let mut rng = Noise(86);
        let data: Vec<_> = (0..2 * n * 24).map(|_| rng.normal()).collect();
        let decode = |input: &[f32]| decode_patches(&w, input, &cs, &unit, &zero).read();
        let pair = decode(&data);
        let separate: Vec<_> = data.chunks_exact(n * 24).flat_map(decode).collect();
        crate::report_digest(
            "vae-tiles.bf16",
            pair.iter().copied().flat_map(u16::to_le_bytes),
        );
        assert_eq!(pair.len(), separate.len());
        #[cfg(h3_metal)]
        assert!(pair == separate, "batching changed a decoded tile");
        #[cfg(h3_cuda)]
        {
            // cuBLAS may choose a different reduction order for a single
            // tile. Hold the GEMM shape fixed and replace only the neighbor
            // when testing exact independence in each slot.
            for (tile, expected) in data
                .chunks_exact(n * 24)
                .zip(pair.chunks_exact(pair.len() / 2))
            {
                let repeated = decode(&tile.repeat(2));
                assert!(
                    repeated.chunks_exact(expected.len()).all(|x| x == expected),
                    "neighbor changed a decoded tile"
                );
            }
            let mae = pair
                .iter()
                .zip(&separate)
                .map(|(&a, &b)| (fp(a) - fp(b)).abs() as f64)
                .sum::<f64>()
                / pair.len() as f64;
            eprintln!("CUDA single versus paired tile MAE {mae}");
            assert!(mae < 0.02, "unexpected normalized pixel error {mae}");
        }
        gpu::trim();
    }

    #[test]
    #[ignore = "requires a GPU and H3 video VAE"]
    fn round_trip() {
        let _pool = crate::Pool::new();
        let _dev = gpu::init();
        let target = dit::Target {
            frames: 22,
            grid: [2, 3],
            steps: 2,
            max_tokens: dit::Target::MAX_TOKENS,
        };
        let dir = &crate::model::vae(&crate::model::cached(), "vae").unwrap();
        let frames: Vec<_> = (0..22)
            .map(|_| Image {
                w: 96,
                h: 64,
                pixels: [209, 120, 65, 255].repeat(96 * 64),
            })
            .collect();
        let code = encode(dir, &frames, &mut Noise(0));
        assert_eq!(code.len(), 96 * 6 * 7);
        gpu::trim();
        let pixels = decode(dir, &code, &target);
        let bytes = gpu::recycled_bytes();
        gpu::trim();
        eprintln!(
            "Recycled Metal buffers after decode: {bytes} bytes, after trim: {} bytes",
            gpu::recycled_bytes()
        );
        assert_eq!(gpu::recycled_bytes(), 0);
        assert!(code.iter().all(|v| v.is_finite()));
        assert_eq!(pixels.len(), target.frames * 96 * 64 * 4);
        assert!(pixels.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
        crate::report_digest(
            "vae-latents.f32",
            code.iter().copied().flat_map(f32::to_le_bytes),
        );
        crate::report_digest("vae-pixels.bgra", pixels.iter().copied());
        let mae = pixels
            .iter()
            .zip([65, 120, 209, 255].iter().cycle())
            .map(|(x, y)| x.abs_diff(*y) as f32)
            .sum::<f32>()
            / pixels.len() as f32;
        eprintln!("VAE pixel MAE {mae} {:?}", &pixels[0..12]);
        assert!(mae < 15.);
    }
}

#[cfg(h3_cuda)]
#[test]
#[ignore = "requires CUDA and the full H3 video VAE"]
fn benchmark_cuda_decode() {
    let _guard = gpu::init();
    let dir = crate::model::vae(&crate::model::cached(), "vae").unwrap();
    let target = dit::Target {
        frames: 124,
        grid: [15, 27],
        steps: 5,
        max_tokens: dit::Target::MAX_TOKENS,
    };
    let mut rng = Noise(42);
    let data: Vec<_> = (0..target.video_tokens() * 96)
        .map(|_| rng.normal())
        .collect();
    let start = std::time::Instant::now();
    let pixels = decode(&dir, &data, &target);
    eprintln!("Video decode {:.3}s", start.elapsed().as_secs_f64());
    assert_eq!(pixels.len(), 124 * 864 * 480 * 4);
    crate::report_digest("cuda-video.bgra", pixels.into_iter());
}
