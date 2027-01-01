// PyTorch CPU randn fills consecutive 16-element blocks from MT19937,
// pairing the first eight radii with the second eight angles.
use native::tensor::round_bf16;
pub fn noise(seed: u64, n: usize) -> impl FnMut() -> Vec<f32> {
    let mut state = [0u32; 624];
    state[0] = seed as u32;
    for i in 1..624 {
        let a = state[i - 1];
        state[i] = 1812433253u32
            .wrapping_mul(a ^ (a >> 30))
            .wrapping_add(i as u32);
    }
    let mut index = 0;
    let mut uniform = move || {
        let y = (state[index] & 0x80000000) | (state[(index + 1) % 624] & 0x7fffffff);
        let mut x = state[(index + 397) % 624] ^ (y >> 1) ^ if y & 1 != 0 { 0x9908b0df } else { 0 };
        state[index] = x;
        index = (index + 1) % 624;
        x ^= x >> 11;
        x ^= (x << 7) & 0x9d2c5680;
        x ^= (x << 15) & 0xefc60000;
        x ^= x >> 18;
        (x & 0xffffff) as f32 / 16777216.
    };
    move || {
        let mut values = vec![0.; 128 * n];
        for group in values.as_chunks_mut::<16>().0 {
            let u: [f32; 16] = std::array::from_fn(|_| uniform());
            for j in 0..8 {
                let r = (-2. * (1. - u[j]).ln()).sqrt();
                // normal_fill_16 multiplies in double precision before the trig calls.
                let phi = (std::f64::consts::TAU * f64::from(u[j + 8])) as f32;
                group[j] = round_bf16(r * phi.cos());
                group[j + 8] = round_bf16(r * phi.sin());
            }
        }
        (0..128 * n)
            .map(|i| values[(i % 128) * n + i / 128])
            .collect()
    }
}
#[test]
fn torch_seed() {
    let mut stream = noise(42, 1500);
    let a = stream();
    assert_ne!(stream(), a);
    assert_eq!(
        [a[0], a[128], a[256], a[384]],
        [1.9296875, 1.484375, 0.90234375, -2.109375]
    );
}
