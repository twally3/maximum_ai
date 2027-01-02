//! Check the bundled speech and independent script timings without downloading weights.
use nemotron_diarization::{LoadOptions, Model, Result, SAMPLE_RATE, read_wav};
use std::path::Path;

fn fixture(name: &str) -> Result<(Vec<f32>, Vec<u8>)> {
    let path = Path::new("examples/fixtures").join(name);
    let bytes = std::fs::read(path.with_extension("wav"))?;
    // These examples use simple 44-byte PCM16 headers with no extra chunks.
    assert_eq!(&bytes[20..24], &[1, 0, 1, 0]);
    assert_eq!(&bytes[34..36], &[16, 0]);
    let audio = read_wav(path.with_extension("wav"))?;
    let script = native::json::read(path.with_extension("json"))?;
    let duration = script.get("duration_ms")?.usize()?;
    assert_eq!(audio.len(), duration * SAMPLE_RATE / 1000);
    assert_eq!(bytes.len(), 44 + audio.len() * 2);
    assert!(audio.iter().all(|s| s.abs() < 1.));
    let mut masks = vec![0u8; duration / 10];
    let mut last_start = 0;
    for turn in script.get("turns")?.array()? {
        let speaker = turn.get("speaker")?.usize()?;
        let start = turn.get("start_ms")?.usize()?;
        let end = turn.get("end_ms")?.usize()?;
        assert!(speaker < 8 && !turn.get("text")?.string()?.trim().is_empty());
        assert!(last_start <= start && start < end && end <= duration);
        assert_eq!((start % 10, end % 10), (0, 0));
        assert!(audio[start * 16..end * 16].iter().any(|s| s.abs() > 0.05));
        for mask in &mut masks[start / 10..end / 10] {
            assert_eq!(*mask & (1 << speaker), 0);
            *mask |= 1 << speaker;
        }
        last_start = start;
    }
    Ok((audio, masks))
}

#[test]
fn bundled_recordings_match_scripts() -> Result<()> {
    for (name, speakers, overlap) in [("dialogue", 2, 0), ("group", 4, 0), ("overlap", 2, 214)] {
        let (_, masks) = fixture(name)?;
        assert_eq!(masks.iter().fold(0, |m, &s| m | s), (1 << speakers) - 1);
        assert_eq!(masks.iter().filter(|m| m.count_ones() > 1).count(), overlap);
    }
    Ok(())
}

#[test]
#[ignore = "requires cached diarization checkpoint"]
fn offline_speakers_and_interruptions() -> Result<()> {
    let model = Model::from_options(&LoadOptions {
        local_files_only: true,
        ..Default::default()
    })?;
    for name in ["dialogue", "group", "overlap"] {
        let (audio, expected) = fixture(name)?;
        let mut actual = vec![0u8; expected.len()];
        for s in model.diarize(&audio)? {
            let from = (s.start * 100.).round() as usize;
            let to = (s.end * 100.).round() as usize;
            for mask in &mut actual[from..to] {
                *mask |= 1 << s.speaker;
            }
        }
        // The line envelopes include internal pauses. Allow boundary variation while
        // checking every speaker change, including each of the three interruptions.
        let mut offset = 0;
        for run in expected.chunk_by(|a, b| a == b) {
            let end = offset + run.len();
            if run[0] != 0 {
                let matches = actual[offset..end].iter().filter(|&&m| m == run[0]).count();
                assert!(
                    matches * 4 >= run.len() * 3,
                    "{name} frames {offset}..{end}"
                );
            }
            offset = end;
        }
        if name != "overlap" {
            assert!(actual.iter().all(|m| m.count_ones() <= 1));
        }
    }
    Ok(())
}
