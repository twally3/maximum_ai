//! Assemble one 22-frame window on device. Only the final BGRA pixels
//! leave the GPU. The last five frames are blended into the next window.
use super::{Tensor, dit::Target, gpu, tiles};

fn axis(size: usize) -> Vec<usize> {
    let starts = tiles(size);
    let side = size.min(16) * 16;
    let mut map = vec![0; size * 16];
    for (i, &start) in starts.iter().enumerate() {
        let overlap = if i == 0 {
            0
        } else {
            side - (start - starts[i - 1]) * 16
        };
        for x in 0..side {
            // Later tiles overwrite earlier tiles, just as in video::tiled.
            map[start * 16 + x] = (i << 16) | (overlap << 8) | x;
        }
    }
    map
}

pub(super) fn decode(
    target: &Target,
    positions: &[(usize, usize)],
    run: impl Fn(usize, &[(usize, usize)]) -> Tensor,
) -> Option<Vec<u8>> {
    let [h, w] = target.grid.map(|d| d * 2);
    let area = h * w * 256;
    let (a, b) = (h.min(16), w.min(16));
    let rows = 7 * a * b + 5;
    let count = positions.len();
    // Keep the original two-tile host path for exceptionally large canvases
    // or devices without room for an entire window plus decoder scratch.
    let bytes = count * rows * 3072 * 2 + area * (22 * 4 + 15 * 4);
    let free = crate::budget::memory().ok()?.0;
    if bytes > 1 << 30 || free < bytes + (7 << 30) {
        return None;
    }
    // Preserve the original GEMM shapes. Larger batches change the
    // cuBLAS accumulation order with little benefit on the 4090.
    const BATCH: usize = 2;
    let cols = tiles(w).len();
    assert_eq!(count, cols * tiles(h).len());
    let coords = Tensor::limits(&[axis(w), axis(h)].concat());
    let patches = Tensor::new(count * rows, 3072);
    let tail = Tensor::new(area, 30);
    let pixels = Tensor::new(area, 44);
    let invalid = Tensor::limits(&[0]);
    let mut video = vec![0; area * target.frames * 4];
    for i in 0..target.frames / 17 {
        for (j, group) in positions.chunks(BATCH).enumerate() {
            let tile = run(i, group);
            assert_eq!(tile.n, group.len() * rows);
            tile.copy_to(0, &patches, j * BATCH * rows, tile.n);
        }
        gpu::map(
            "stitch",
            &[&patches, &coords, &tail, &pixels, &invalid],
            &[area, w * 16, a, b, cols, usize::from(i > 0)],
            area,
        );
        pixels.read_pixels(&mut video[i * 17 * area * 4..][..22 * area * 4]);
        eprintln!("Decoded chunk {}/{}", i + 1, target.frames / 17);
    }
    assert_eq!(invalid.read(), [0, 0], "invalid VAE output");
    Some(video)
}

#[test]
#[ignore = "requires CUDA"]
fn tiled_windows_match_host() {
    let _guard = gpu::init();
    let target = Target {
        grid: [9, 10],
        frames: 39,
        steps: 2,
        max_tokens: Target::MAX_TOKENS,
    };
    let [h, w] = target.grid.map(|d| d * 2);
    let coords: Vec<_> = tiles(h)
        .into_iter()
        .flat_map(|y| tiles(w).into_iter().map(move |x| (y, x)))
        .collect();
    let pattern = |i: usize, (y, x): (usize, usize)| {
        let bias = 23 * i + 17 * y + x;
        (0..(7 * 16 * 16 + 5) * 3072)
            .map(|k| gpu::bf(((k * 13 + bias) % 257) as f32 / 52. - 2.5))
            .collect::<Vec<_>>()
    };
    let Some(result) = decode(&target, &coords, |i, batch| {
        let data: Vec<_> = batch.iter().flat_map(|&p| pattern(i, p)).collect();
        Tensor::from(&data, 3072)
    }) else {
        return;
    };
    let (tx, rx) = std::sync::mpsc::channel();
    for i in 0..2 {
        for &p in &coords {
            tx.send(pattern(i, p)).unwrap();
        }
    }
    let reference = super::assemble(&target, rx);
    assert_eq!(result.len(), reference.len());
    assert_eq!(
        result.iter().zip(reference).position(|(&a, b)| a != b),
        None
    );
}
