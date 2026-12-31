//! Join a regenerated section to an existing 48 kHz recording. Frame
//! coordinates refer to the source until the right side of the replacement.
use crate::{Result, Tensor, invalid};
use std::ops::Range;

const FRAME: usize = 1920 * 2;
const FADE: usize = 960;
const MARGIN: usize = 16;

pub(crate) fn check(source: &Tensor, frames: usize) -> Result<()> {
    if source.cols != 2
        || source.rows.checked_mul(2) != Some(source.data.len())
        || source.data.len().div_ceil(FRAME) != frames
        || !source.finite()
    {
        return Err(invalid(
            "Edit audio must be finite 48 kHz stereo matching the source codes",
        ));
    }
    Ok(())
}

pub(crate) fn join(
    source: &Tensor,
    range: Range<usize>,
    frames: usize,
    decoded: &[f32],
    begin: usize,
) -> Result<Tensor> {
    let pcm = &source.data;
    let total = pcm.len().div_ceil(FRAME);
    let (start, end) = (range.start, range.end);
    if frames == 0 && (start == 0 || end == total) {
        // A cut at either edge has only one surviving side, no new seam.
        let mut data = if start == 0 {
            pcm[end * FRAME..].to_vec()
        } else {
            pcm[..start * FRAME].to_vec()
        };
        let len = data.len() / 2;
        let fade = FADE.min(len);
        for i in 0..fade {
            let at = if start == 0 { i } else { len - 1 - i };
            let gain = i as f32 / fade.saturating_sub(1).max(1) as f32;
            data[at * 2] *= gain;
            data[at * 2 + 1] *= gain;
        }
        return Tensor::from_vec(len, 2, data);
    }
    let before = start.min(MARGIN);
    let after = (total - end).min(MARGIN);
    let first = (start - before) * FRAME;
    let last = ((end + after) * FRAME).min(pcm.len());
    let offset = first - begin * FRAME;
    let tail = last.saturating_sub(end * FRAME);
    let count = (before + frames) * FRAME + tail;
    let mut data = Vec::with_capacity(first + count + pcm.len() - last);
    data.extend_from_slice(&pcm[..first]);
    data.extend_from_slice(&decoded[offset..offset + count]);
    data.extend_from_slice(&pcm[last..]);
    for i in 0..FADE {
        let mix = i as f32 / (FADE - 1) as f32;
        for ch in 0..2 {
            let a = first + i * 2 + ch;
            data[a] = data[a] * mix + pcm[a] * (1. - mix);
            if tail >= FADE * 2 {
                let back = (FADE - i) * 2 - ch;
                let b = first + count - back;
                data[b] = data[b] * (1. - mix) + pcm[last - back] * mix;
            }
        }
    }
    Tensor::from_vec(data.len() / 2, 2, data)
}

#[test]
fn preserve_pcm_outside_both_joins() -> Result<()> {
    let samples = FRAME * 80 - 14;
    let mut source = Tensor::from_vec(samples / 2, 2, vec![0.25; samples])?;
    source.data[60 * FRAME..].fill(-0.25);
    check(&source, 80)?;
    assert!(check(&source, 79).is_err());
    let decoded = vec![1.; FRAME * 64];
    for (end, frames) in [(48, 0), (32, 8), (48, 14)] {
        let out = join(&source, 32..end, frames, &decoded, 12)?;
        let right = (32 + frames + MARGIN) * FRAME;
        assert_eq!(&out.data[..16 * FRAME + 2], &source.data[..16 * FRAME + 2]);
        assert_eq!(out.data[16 * FRAME + FADE * 2 - 1], 1.);
        assert_eq!(
            &out.data[right - 2..],
            &source.data[(end + MARGIN) * FRAME - 2..]
        );
        assert_eq!(out.data[right - FADE * 2], 1.);
    }
    let head = join(&source, 0..8, 0, &[], 0)?;
    assert_eq!(&head.data[..2], &[0., 0.]);
    assert_eq!(&head.data[FADE * 2..], &source.data[8 * FRAME + FADE * 2..]);
    let tail = join(&source, 70..80, 0, &[], 0)?;
    assert_eq!(tail.data.len(), 70 * FRAME);
    assert_eq!(tail.data[70 * FRAME - 1], 0.);
    let extension = join(&source, 80..80, 4, &decoded, 40)?;
    assert_eq!(extension.data.len(), 84 * FRAME);
    assert_eq!(extension.data.last(), Some(&1.));
    Ok(())
}
