use super::*;

fn decode(data: &[u8], kind: Kind, target: &Target, edge: usize) -> Result<Reference> {
    read_reference(&mut io::Cursor::new(data), kind, target, edge)
}

#[test]
fn round_trip() -> io::Result<()> {
    let dir = crate::test_dir::TestDir::new();
    let path = dir.0.join("test.avi");
    let t = Target {
        grid: [2, 3],
        frames: 22,
        steps: 2,
        max_tokens: 65536,
    };
    let video = [20, 60, 200, 255].repeat(96 * 64 * 22);
    let audio = [0.25, -0.5].repeat(32000);
    save(&path, &t, &video, &audio)?;
    assert!(save(&path, &t, &video, &audio).is_err());
    let file = std::fs::read(path)?;
    assert_eq!(word(&file, 4).unwrap() as usize + 8, file.len());
    let r = decode(&file, Kind::Video, &t, 0).unwrap();
    assert_eq!(r.frames.len(), 22);
    assert_eq!(&r.frames[12].pixels[..4], &[200, 60, 20, 255]);
    assert_eq!(r.audio, audio[..22 * 32000 / 24 * 2]);
    Ok(())
}

#[test]
fn bottom_up_bmp_and_mono_wav() {
    let target = Target {
        grid: [1, 1],
        frames: 22,
        steps: 2,
        max_tokens: 1024,
    };
    let mut bmp = b"BM".to_vec();
    words(
        &mut bmp,
        &[62, 0, 54, 40, 1, 2, 1 | (24 << 16), 0, 8, 0, 0, 0, 0],
    );
    bmp.extend([0, 0, 255, 0, 255, 0, 0, 0]);
    let img = decode(&bmp, Kind::First, &target, 32)
        .unwrap()
        .frames
        .remove(0);
    assert_eq!(&img.pixels[..4], &[0, 0, 255, 255]);
    assert_eq!(&img.pixels[31 * 32 * 4..][..4], &[255, 0, 0, 255]);
    bmp.pop();
    assert!(decode(&bmp, Kind::First, &target, 32).is_err());
    let mut wav = b"RIFF".to_vec();
    words(&mut wav, &[40]);
    wav.extend(b"WAVE");
    let mut fmt = Vec::new();
    words(&mut fmt, &[1 | (1 << 16), 16000, 32000, 2 | (16 << 16)]);
    chunk(&mut wav, b"fmt ", &fmt);
    chunk(&mut wav, b"data", &[0, 0, 0, 64]);
    let audio = decode(&wav, Kind::Audio, &target, 0).unwrap().audio;
    assert_eq!(
        audio,
        polyphase::resample(vec![0., 0., 0.5, 0.5], 16000, 32000).unwrap()
    );
}

const TARGET: Target = Target {
    grid: [1, 1],
    frames: 22,
    steps: 2,
    max_tokens: 65536,
};

fn wave(rate: u32, channels: u32, tag: u32, extensible: bool, data: &[u8]) -> Vec<u8> {
    let bits = if tag == 1 { 16 } else { 32 };
    let align = channels * bits / 8;
    let mut fmt = Vec::new();
    let code = if extensible { 0xfffe } else { tag };
    words(
        &mut fmt,
        &[
            code | channels << 16,
            rate,
            rate * align,
            align | bits << 16,
        ],
    );
    if extensible {
        words(
            &mut fmt,
            &[22 | bits << 16, 3, tag, 0x00100000, 0xaa000080, 0x719b3800],
        );
    }
    let mut riff = b"RIFF\0\0\0\0WAVE".to_vec();
    chunk(&mut riff, b"fmt ", &fmt);
    chunk(&mut riff, b"data", data);
    let len = (riff.len() - 8) as u32;
    riff[4..8].copy_from_slice(&len.to_le_bytes());
    riff
}

#[test]
fn extensible_audio_and_riff_bounds() {
    for (code, frame) in [
        (1, vec![0, 32, 0, 192]),
        (
            3,
            [0.25f32, -0.5]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        ),
    ] {
        let wav = wave(32000, 2, code, true, &frame);
        assert_eq!(
            decode(&wav, Kind::Audio, &TARGET, 0).unwrap().audio,
            [0.25, -0.5]
        );
        let high_rate = wave(96000, 2, code, true, &frame.repeat(300));
        assert_eq!(
            decode(&high_rate, Kind::Audio, &TARGET, 0)
                .unwrap()
                .audio
                .len(),
            200
        );
        for (offset, byte) in [
            (0, b'X'),
            (4, 4),
            (32, 1),
            (36, 21),
            (46, 1),
            (59, 0),
            (64, 255),
        ] {
            let mut bad = wav.clone();
            bad[offset] = byte;
            assert!(
                decode(&bad, Kind::Audio, &TARGET, 0).is_err(),
                "offset {offset}"
            );
        }
        assert!(
            decode(
                &wave(32000, 2, code, true, &frame[..frame.len() / 2]),
                Kind::Audio,
                &TARGET,
                0
            )
            .is_err()
        );
    }
}

#[test]
fn resampling_preserves_passband_and_suppresses_aliases() {
    let sine = |hz: f64, i: usize, rate: f64| (std::f64::consts::TAU * hz * i as f64 / rate).sin();
    let pcm: Vec<_> = (0..24000)
        .flat_map(|i| {
            [1000., 20000.]
                .into_iter()
                .flat_map(move |hz| ((sine(hz, i, 48000.) * 4096.) as i16).to_le_bytes())
        })
        .collect();
    let audio = decode(&wave(48000, 2, 1, false, &pcm), Kind::Audio, &TARGET, 0)
        .unwrap()
        .audio;
    let amplitude = |channel: usize, hz| {
        audio
            .as_chunks::<2>()
            .0
            .iter()
            .enumerate()
            .map(|(i, s)| f64::from(s[channel]) * sine(hz, i, 32000.))
            .sum::<f64>()
            .abs()
            * 4.
            / audio.len() as f64
    };
    assert_eq!(audio.len(), 32000);
    assert!((amplitude(0, 1000.) - 0.125).abs() < 0.001);
    assert!(amplitude(1, 1000.) < 0.0001);
    assert!(amplitude(1, 12000.) < 0.001);
}

struct Counted<'a> {
    reader: io::Cursor<&'a [u8]>,
    bytes: usize,
}
impl Read for Counted<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.reader.read(buf)?;
        self.bytes += n;
        Ok(n)
    }
}
impl Seek for Counted<'_> {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.reader.seek(pos)
    }
}
fn counted(data: &[u8], kind: Kind) -> (Reference, usize) {
    let mut input = Counted {
        reader: io::Cursor::new(data),
        bytes: 0,
    };
    let reference = read_reference(&mut input, kind, &TARGET, 32).unwrap();
    (reference, input.bytes)
}

#[test]
fn wav_prefix_includes_filter_support() {
    let limit = TARGET.frames * 32000 / 24;
    let samples: Vec<_> = (0..48000).map(|i| (i as f32 * 0.13).sin()).collect();
    let pcm: Vec<_> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (r, bytes) = counted(&wave(48000, 1, 3, false, &pcm), Kind::Audio);
    let (long, long_bytes) = counted(&wave(48000, 1, 3, false, &pcm.repeat(4)), Kind::Audio);
    let full = polyphase::resample(
        samples.into_iter().flat_map(|v| [v, v]).collect(),
        48000,
        32000,
    )
    .unwrap();
    assert_eq!(r.audio, full[..2 * limit]);
    assert_eq!(r.audio, long.audio);
    assert_eq!(bytes, long_bytes);
    assert!(bytes < pcm.len());
}

#[test]
fn avi_reads_only_requested_frames_and_audio() -> io::Result<()> {
    let dir = crate::test_dir::TestDir::new();
    let movie = |frames| -> io::Result<Vec<u8>> {
        let path = dir.0.join(format!("{frames}.avi"));
        let t = Target { frames, ..TARGET };
        save(
            &path,
            &t,
            &[1, 2, 3, 255].repeat(32 * 32 * frames),
            &[0.25, -0.5].repeat(frames * 32000 / 24),
        )?;
        std::fs::read(path)
    };
    let short = movie(22)?;
    let (a, bytes) = counted(&short, Kind::Video);
    let (b, long_bytes) = counted(&movie(73)?, Kind::Video);
    assert_eq!(bytes, long_bytes);
    assert!(bytes <= short.len());
    assert_eq!(a.audio, b.audio);
    assert_eq!(b.frames.len(), 22);
    for (x, y) in a.frames.iter().zip(b.frames) {
        assert_eq!(x.pixels, y.pixels);
    }
    let movi = short.windows(4).position(|v| v == b"movi").unwrap();
    for pos in [0, 4, movi - 4, movi + 8] {
        let mut bad = short.clone();
        bad[pos..pos + 4].copy_from_slice(&4u32.to_le_bytes());
        assert!(decode(&bad, Kind::Video, &TARGET, 0).is_err());
    }
    Ok(())
}

#[test]
fn failed_export_can_retry_without_disturbing_completed_seeds() -> io::Result<()> {
    let dir = crate::test_dir::TestDir::new();
    let first = dir.0.join("clip.avi");
    let second = dir.0.join("clip-seed-7.avi");
    publish(&first, |out| out.write_all(b"first seed"))?;
    let error = publish(&second, |out| {
        out.write_all(b"RIFF")?;
        out.flush()?;
        assert!(!second.exists());
        Err(io::Error::other("injected write error"))
    })
    .unwrap_err();
    assert_eq!(error.to_string(), "injected write error");
    assert!(!second.exists());
    assert_eq!(fs::read_dir(&dir.0)?.count(), 1);
    publish(&second, |out| out.write_all(b"retry"))?;
    assert_eq!(fs::read(first)?, b"first seed");
    assert_eq!(fs::read(second)?, b"retry");
    Ok(())
}

#[test]
fn concurrent_export_does_not_replace_destination() -> io::Result<()> {
    let dir = crate::test_dir::TestDir::new();
    let path = dir.0.join("race.avi");
    let error = publish(&path, |out| {
        out.write_all(b"late")?;
        publish(&path, |winner| winner.write_all(b"winner"))
    })
    .unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::AlreadyExists);
    assert_eq!(fs::read(path)?, b"winner");
    assert_eq!(fs::read_dir(&dir.0)?.count(), 1);
    Ok(())
}
