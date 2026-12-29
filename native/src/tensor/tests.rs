use super::*;

#[test]
fn tensor_shapes_slices_and_append() -> Result<()> {
    assert!(Tensor::from_vec(2, 3, vec![0.; 5]).is_err());
    assert!(Tensor::from_vec(usize::MAX, 2, vec![]).is_err());
    let source = Tensor::from_vec(3, 2, vec![1., 2., 3., 4., 5., 6.])?;
    let mut copy = source.slice(1, 3);
    copy.row_mut(0)[0] = 7.;
    copy.append(&source.slice(0, 1));
    assert_eq!(source.row(1), [3., 4.]);
    assert_eq!((copy.rows, copy.cols), (3, 2));
    assert_eq!(copy.data, [7., 4., 5., 6., 1., 2.]);
    Ok(())
}

#[test]
fn bf16_rounds_ties_to_even_and_preserves_special_values() {
    for (input, expected) in [
        (0x3f80_8000, 0x3f80_0000),
        (0x3f81_8000, 0x3f82_0000),
        (0xbf80_8001, 0xbf81_0000),
        (0x8000_0000, 0x8000_0000),
        (0x7f80_0000, 0x7f80_0000),
    ] {
        assert_eq!(round_bf16(f32::from_bits(input)).to_bits(), expected);
    }
    assert!(round_bf16(f32::from_bits(0x7f80_0001)).is_nan());
}

#[test]
fn gemm_handles_transpose_padding_accumulation_and_single_row() {
    // [1 2 3; 4 5 6] * [1 2; 3 4; 5 6], padded with sentinels.
    let a = [1., 2., 3., 99., 4., 5., 6.];
    let b = [1., 2., 99., 3., 4., 99., 5., 6.];
    let bt = [1., 3., 5., 99., 2., 4., 6.];
    for (matrix, transposed, stride) in [(&b[..], false, 3), (&bt[..], true, 4)] {
        for rows in [1, 2] {
            let mut c = [2., 4., 99., 6., 8., 99.];
            gemm_cpu(
                &a, matrix, &mut c, rows, 2, 3, transposed, 4, stride, 3, 0.5,
            );
            assert_eq!(c[..3], [23., 30., 99.]);
            assert_eq!(
                c[3..],
                if rows == 2 {
                    [52., 68., 99.]
                } else {
                    [6., 8., 99.]
                }
            );
        }
    }
}

#[test]
fn softmax_scales_only_visible_keys_and_stays_finite() {
    let mut scores = [1000., 998., 996., f32::INFINITY];
    softmax_row(&mut scores, &mut [0.; 3], 3, 0.5);
    let total = 1. + (-1f32).exp() + (-2f32).exp();
    for (i, probability) in scores[..3].iter().enumerate() {
        assert!((probability - (-(i as f32)).exp() / total).abs() < 1e-6);
    }
    assert_eq!(scores[3], 0.);
}

#[test]
fn vector_activations_match_scalar_values() {
    let input = [-9., -2., 0., 0.125, 1., 4.];
    let mut sine = input;
    sin_slice(&mut sine);
    let mut gated = input;
    silu_slice(&mut gated, false);
    for (i, x) in input.into_iter().enumerate() {
        assert!((sine[i] - x.sin()).abs() < 1e-6);
        assert!((gated[i] - silu(x)).abs() < 1e-6);
    }
}

#[cfg(not(feature = "metal"))]
#[test]
fn cpu_build_uses_accelerate() {
    assert!(!metal_available());
    assert_eq!(backend_name(), "Accelerate CPU");
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "requires a Metal device"]
fn metal_gemm_matches_accelerate() {
    assert!(metal_available());
    let (m, n, k) = (64, 96, 128);
    let a: Vec<_> = (0..m * k).map(|i| (i % 13) as f32 / 16. - 0.5).collect();
    let b: Vec<_> = (0..n * k).map(|i| (i % 17) as f32 / 16. - 0.5).collect();
    for transpose in [false, true] {
        let ldb = if transpose { k } else { n };
        let mut expected = vec![1.; m * n];
        let mut actual = expected.clone();
        gemm_cpu(&a, &b, &mut expected, m, n, k, transpose, k, ldb, n, 0.5);
        // Call the bridge directly so a CPU fallback cannot pass this test.
        // The buffers contain m*k, n*k and m*n contiguous elements respectively.
        let ok = unsafe {
            maximum_metal_gemm(
                a.as_ptr(),
                b.as_ptr(),
                actual.as_mut_ptr(),
                m,
                n,
                k,
                transpose.into(),
                k,
                ldb,
                n,
                0.5,
            )
        };
        assert_ne!(ok, 0);
        assert_eq!(actual, expected); // Small dyadic inputs keep every sum exact.
    }
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "requires a Metal device"]
fn tiled_attention_matches_scalar_reference() -> Result<()> {
    // Cross a 256-row tile with a non-aligned key count and two query heads per KV head.
    let (rows, prefix, heads, kv, dim) = (259, 4, 4, 2, 16);
    let matrix = |rows, cols, period| {
        Tensor::from_vec(
            rows,
            cols,
            (0..rows * cols)
                .map(|i| (i % period) as f32 / period as f32 - 0.5)
                .collect(),
        )
    };
    let q = matrix(rows, heads * dim, 19)?;
    let k = matrix(rows + prefix, kv * dim, 23)?;
    let v = matrix(rows + prefix, kv * dim, 29)?;
    for compute in [
        ComputeConfig::CPU,
        ComputeConfig {
            attention: crate::runtime::Attention::Cpu,
            ..Default::default()
        },
    ] {
        assert!(gpu_attention(compute, &q, &k, &v, heads, kv, dim, None).is_none());
    }
    for causal in [None, Some(prefix)] {
        let output = gpu_attention(ComputeConfig::default(), &q, &k, &v, heads, kv, dim, causal)
            .expect("Metal attention must run");
        for row in [0, 1, 127, 255, 256, 258] {
            let visible = causal.map_or(k.rows, |p| p + row + 1);
            for head in 0..heads {
                let query = &q.row(row)[head * dim..(head + 1) * dim];
                let offset = head / (heads / kv) * dim;
                let mut sum = vec![0.; dim];
                let mut denominator = 0.;
                for key in 0..visible {
                    let dot: f32 = query
                        .iter()
                        .zip(&k.row(key)[offset..])
                        .map(|(a, b)| a * b)
                        .sum();
                    let weight = (dot / (dim as f32).sqrt()).exp();
                    denominator += weight;
                    for (d, value) in sum.iter_mut().enumerate() {
                        *value += weight * v.row(key)[offset + d];
                    }
                }
                for (d, value) in sum.into_iter().enumerate() {
                    let actual = output.row(row)[head * dim + d];
                    let expected = value / denominator;
                    assert_eq!(actual, round_bf16(actual));
                    assert!(
                        (actual - expected).abs() < 1e-6 + 0.004 * expected.abs(),
                        "{causal:?} row {row} head {head} component {d}: {actual} vs {expected}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn row_normalization_centers_and_scales() {
    let mut row = [1., 3., 5.];
    normalize_row(&mut row);
    let expected = 2.0 / (8.0f32 / 3.0 + 1e-5).sqrt();
    assert!((row[0] + expected).abs() < 1e-6 && (row[2] - expected).abs() < 1e-6);
    assert_eq!(row[1], 0.);
    let mut flat = [4.; 8];
    normalize_row(&mut flat);
    assert_eq!(flat, [0.; 8]);
}
