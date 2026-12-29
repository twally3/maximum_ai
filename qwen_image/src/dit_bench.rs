//! Compare original, packed and approximate denoising on one loaded block.
//! Keep both sets of weights in memory so storage and first-use compilation
//! do not influence the timed portion.
use super::*;
use std::time::Instant;

#[test]
#[ignore = "requires Metal and the Turbo checkpoint"]
fn benchmark_dit_block() {
    let _device = gpu::init().unwrap();
    let w = Weights::open(crate::releases::cached("turbo"), "transformer").unwrap();
    let name = "transformer_blocks.3";
    let block = Block::load(&w, name, crate::Precision::Bf16);
    let qw = w.get(&format!("{name}.attn.norm_q.weight"));
    let kw = w.get(&format!("{name}.attn.norm_k.weight"));
    let project = |x: &Tensor, key: &str| w.linear(x, &format!("{name}.{key}"));
    let mut seed = 42u32;
    let mut data = |n| {
        Tensor::upload(n, 4096, |s| {
            for word in s {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *word = bf((seed as i32 as f32) / 2e9);
            }
        })
    };
    let prefix = (data(24), data(24));
    let m = data(4).view(16384);
    let join = |p: &Tensor, t: Tensor| {
        let y = Tensor::new(p.n + t.n, t.d);
        p.copy_to(0, &y, 0, p.n);
        t.copy_to(0, &y, p.n, t.n);
        y
    };
    for (n, width) in [(1024, 32), (16512, 172)] {
        let x = data(n);
        let cs = Tensor::phases(n, 128, |i, j| (i + j) as f32);
        let old = || {
            let z = x.adaptive(&m, 0);
            let k = project(&z, "attn.to_k").norm_rope(kw, &cs, true);
            let v = project(&z, "attn.to_v");
            let q = project(&z, "attn.to_q").norm_rope(qw, &cs, true);
            let a = q.dense(&join(&prefix.0, k), &join(&prefix.1, v), 128);
            let y = x.gated(&project(&a, "attn.to_out.0"), &m, 4096);
            let z = y.adaptive(&m, 8192);
            let h = project(&z, "img_mlp.gate_layer").swiglu(&project(&z, "img_mlp.proj"));
            y.gated(&project(&h, "img_mlp.out"), &m, 12288)
        };
        let packed_block = |merge: bool| {
            let [q, k, v] =
                block
                    .project_qkv(&x.adaptive(&m, 0))
                    .unpack_qkv(0, qw, kw, &cs, Some(&prefix));
            let a = if merge {
                q.merged_attention(&k, &v, width)
            } else {
                q.dense(&k, &v, 128)
            };
            let y = x.gated(&block.output(&a), &m, 4096);
            y.gated(&block.mlp(&y.adaptive(&m, 8192)), &m, 12288)
        };
        let new = || packed_block(false);
        let merged = || packed_block(true);
        let calls: [&dyn Fn() -> Tensor; 3] = [&old, &new, &merged];
        let reference = old().read();
        let packed = new().read();
        let changed = reference
            .iter()
            .zip(&packed)
            .filter(|(a, b)| a != b)
            .count();
        eprintln!(
            "{n} tokens, {changed} differing BF16 values of {}",
            reference.len()
        );
        drop(reference);
        drop(packed);
        merged();
        gpu::wait();
        // Each variant appears in each position twice, once on either side
        // of the midpoint. Exclude the warm-up for every shape and path.
        let mut times = [Vec::new(), Vec::new(), Vec::new()];
        for order in [
            [0, 1, 2],
            [1, 2, 0],
            [2, 0, 1],
            [1, 0, 2],
            [0, 2, 1],
            [2, 1, 0],
        ] {
            for j in order {
                let start = Instant::now();
                calls[j]();
                gpu::wait();
                times[j].push(start.elapsed().as_secs_f64() * 1000.);
            }
        }
        for (label, mut samples) in ["original", "packed", "merged"].into_iter().zip(times) {
            samples.sort_by(f64::total_cmp);
            eprintln!(
                "{n} tokens {label} median {:.2} ms",
                (samples[2] + samples[3]) / 2.
            );
        }
        gpu::trim();
    }
}
