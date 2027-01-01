use breeze_tts::*;
use std::time::Instant;

#[test]
#[ignore = "requires cached Breeze TTS 2 release"]
fn checkpoint() -> Result<()> {
    let now = Instant::now();
    let model = Breeze::load(&Options {
        backend: std::env::var("BREEZE_BACKEND")
            .unwrap_or_else(|_| "cpu".into())
            .parse()?,
        local_files_only: true,
        ..Default::default()
    })?;
    eprintln!("loaded {:?} in {:?}", model.backend(), now.elapsed());
    let mut g = Generation {
        max_new_tokens: 3,
        ..Default::default()
    };
    g.backbone.do_sample = false;
    g.depth.do_sample = false;
    // Captured with the reference model in FP32 eager mode. The reference
    // audio fixture uses the first two English frames, before codec decoding.
    const EN: [usize; 48] = [
        1342, 1913, 132, 826, 1449, 1406, 1576, 702, 886, 1454, 1481, 572, 37, 541, 259, 64, 1175,
        1423, 803, 486, 1680, 528, 790, 1592, 34, 176, 1027, 815, 526, 1814, 848, 82, 1056, 1121,
        1203, 1440, 963, 1837, 220, 1890, 879, 1313, 736, 1264, 1596, 1377, 1227, 859,
    ];
    const DESIGN: [usize; 48] = [
        1221, 962, 69, 1357, 1449, 372, 1579, 1828, 1401, 1447, 1137, 190, 58, 998, 732, 1410, 678,
        1602, 1054, 54, 1457, 877, 1751, 1035, 655, 990, 1843, 1322, 199, 914, 289, 143, 1925, 943,
        1054, 54, 1750, 877, 1751, 405, 1662, 1998, 543, 71, 977, 1848, 218, 1491,
    ];
    const ZH: [usize; 48] = [
        1221, 362, 1473, 875, 1319, 1463, 1505, 1870, 39, 387, 561, 1114, 1196, 1412, 476, 453,
        210, 1010, 1473, 875, 1194, 1299, 736, 227, 417, 1922, 1456, 591, 1182, 1401, 1542, 1164,
        294, 1010, 1473, 875, 1194, 1299, 1916, 1718, 1918, 684, 870, 1666, 1243, 774, 1013, 378,
    ];
    const CLONE: [usize; 48] = [
        552, 607, 366, 1407, 1449, 1757, 191, 1826, 770, 920, 1747, 190, 2028, 2006, 1170, 1823,
        146, 1757, 1741, 1285, 1134, 492, 702, 416, 404, 6, 129, 1697, 1179, 1283, 917, 1933, 1506,
        835, 153, 85, 617, 1129, 35, 1760, 1771, 1041, 166, 1699, 1460, 924, 15, 103,
    ];
    const DIRECTION: [usize; 48] = [
        552, 782, 949, 1407, 1449, 616, 959, 533, 968, 516, 474, 986, 278, 1298, 1888, 608, 146,
        758, 216, 602, 452, 517, 948, 211, 1129, 710, 258, 1547, 1730, 902, 887, 1031, 397, 1718,
        619, 619, 1767, 46, 995, 1891, 247, 614, 838, 596, 805, 1089, 612, 129,
    ];
    let reference = Reference {
        transcript: "Hello world!".into(),
        codes: AudioCodes::new(2, 16, EN[..32].to_vec())?,
    };
    assert_eq!(
        model.tokenizer().encode("[S0]  Hi 🤗!")?,
        [2, 262146, 138, 10979, 223603, 236888]
    );
    assert_eq!(
        model
            .tokenizer()
            .encode("[S0]<ins_bos>Speak clearly.<ins_eos>(sigh) Hello.")?,
        [
            2, 262146, 262156, 130171, 8207, 236761, 262157, 236769, 228772, 236768, 26352, 236761
        ]
    );
    for (s, ins, scale, with_reference, expected) in [
        ("Hello world!", "", 1., false, EN),
        ("Hello world!", "", 1., false, EN),
        ("(sigh) Hello.", "Speak clearly.", 4., false, DESIGN),
        ("[笑] 欢迎来到今晚的故事时间。", "", 1., false, ZH),
        ("Good morning.", "", 1., true, CLONE),
        ("Good morning.", "Speak clearly.", 4., true, DIRECTION),
    ] {
        let mut r = Request::new(s);
        r.instruction = ins.into();
        if with_reference {
            r.reference = Some(reference.clone());
        }
        g.cfg_scale = scale;
        let start = Instant::now();
        let codes = model.codes(&[r], &g)?.remove(0);
        eprintln!("{s} cfg={scale} {:?}", start.elapsed());
        assert_eq!(codes.data, expected);
        let full = model.codec().decode(&codes)?;
        let mut stream = model.codec().stream();
        let mut samples = vec![];
        for i in 0..codes.frames {
            samples.extend(stream.decode(&codes.slice(i, i + 1))?);
        }
        assert_eq!(samples.len(), 3 * 1920);
        assert_eq!(samples.len(), full.samples.len());
        assert!(samples.iter().any(|x| x.abs() > 1e-5));
        assert!(
            samples
                .iter()
                .zip(&full.samples)
                .all(|(a, b)| (a - b).abs() < 1e-4)
        );
    }
    g.cfg_scale = 1.;
    let requests = [
        Request::new("Hello world!"),
        Request::new("[笑] 欢迎来到今晚的故事时间。"),
    ];
    let batch = model.codes(&requests, &g)?;
    assert_eq!(batch[0].data, EN);
    assert_eq!(batch[1].data, ZH);
    // Retain some of the English prompt's first frames, then ask the
    // model to continue it. Omitting the reference must preserve the exact
    // ending, including the decoder context at the transition.
    let mut continuation = Request::new("world!");
    continuation.reference = Some(Reference {
        transcript: "Hello".into(),
        codes: batch[0].clone(),
    });
    for drop_last_frame in [false, true] {
        let options = Continuation {
            drop_last_frame,
            ..Default::default()
        };
        let full = model.continue_speech(&continuation, &g, options)?;
        let ending = model.continue_speech(
            &continuation,
            &g,
            Continuation {
                omit_reference: true,
                ..options
            },
        )?;
        let retained = batch[0].frames - usize::from(drop_last_frame);
        assert_eq!(ending.samples.len(), g.max_new_tokens * 1920);
        assert_eq!(full.samples[retained * 1920..], ending.samples);
    }
    // A zero guidance scale uses only the negative prompt. With dual
    // guidance the pure reference branch should reproduce the clone.
    let mut directed = Request::new("Good morning.");
    directed.reference = Some(reference);
    directed.instruction = "Speak clearly.".into();
    g.cfg_scale = 0.;
    assert_eq!(
        model.codes(std::slice::from_ref(&directed), &g)?[0].data,
        CLONE
    );
    g.cfg_scale = 1.;
    g.dual_cfg = Some((1., 0.));
    assert_eq!(model.codes(&[directed], &g)?[0].data, CLONE);
    g.dual_cfg = None;
    let mut counts = vec![];
    model.stream_chunks(&requests[0], &g, 2, |frames, samples| {
        counts.push(frames.len());
        assert_eq!(samples.len(), frames.len() * 1920);
        Ok(())
    })?;
    assert_eq!(counts, [2, 1]);
    let mut g = Generation {
        max_new_tokens: 2,
        ..Default::default()
    };
    let first = model.codes(&requests[..1], &g)?;
    assert!(
        model
            .stream(&requests[0], &g, |_, _| Err(native::invalid("cancel")))
            .is_err()
    );
    assert_eq!(model.codes(&requests[..1], &g)?[0].data, first[0].data);
    let spoken = model.codec().decode(&batch[0])?;
    let encoded = model.reference(&spoken, "Hello world!")?;
    assert_eq!(encoded.codes.frames, 3);
    assert_eq!(encoded.codes.quantizers, 16);
    assert!(encoded.codes.data.iter().all(|&id| id < 2048));
    g.seed += 1;
    assert_ne!(model.codes(&requests[..1], &g)?[0].data, first[0].data);
    Ok(())
}

#[test]
#[ignore = "requires cached Breeze TTS 2 release"]
fn codec_window() -> Result<()> {
    let model = Breeze::load(&Options {
        backend: std::env::var("BREEZE_BACKEND")
            .unwrap_or_else(|_| "cpu".into())
            .parse()?,
        local_files_only: true,
        ..Default::default()
    })?;
    let codes = AudioCodes::new(80, 16, (0..80 * 16).map(|x| x * 37 % 2048).collect())?;
    let expected = model.codec().decode(&codes)?;
    let mut decoder = model.codec().stream();
    let mut samples = vec![];
    let mut start = 0;
    // Vary the chunk size across the decoder's 72-frame attention window.
    for end in [1, 3, 4, 13, 45, 71, 72, 74, 79, 80] {
        samples.extend(decoder.decode(&codes.slice(start, end))?);
        start = end;
    }
    assert_eq!(samples.len(), 80 * 1920);
    let max = samples
        .iter()
        .zip(&expected.samples)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    assert!(max < 1e-4, "decoder window error {max}");
    Ok(())
}

#[test]
#[ignore = "benchmark requires cached Breeze TTS 2 release"]
fn warm_timings() -> Result<()> {
    let model = Breeze::load(&Options {
        backend: std::env::var("BREEZE_BACKEND")
            .unwrap_or_else(|_| "cpu".into())
            .parse()?,
        local_files_only: true,
        ..Default::default()
    })?;
    let mut g = Generation {
        max_new_tokens: 3,
        ..Default::default()
    };
    g.backbone.do_sample = false;
    g.depth.do_sample = false;
    for (text, instruction, cfg, runs) in [
        ("Hello world!", "", 1., 5),
        ("(sigh) Hello.", "Speak clearly.", 4., 3),
    ] {
        let mut request = Request::new(text);
        request.instruction = instruction.into();
        g.cfg_scale = cfg;
        let mut times = vec![];
        for i in 0..=runs {
            let start = Instant::now();
            let codes = model.codes(std::slice::from_ref(&request), &g)?;
            let elapsed = start.elapsed();
            assert_eq!(codes[0].frames, 3);
            if i > 0 {
                times.push(elapsed);
            }
        }
        times.sort();
        eprintln!(
            "{:?} {text} median {:?}, runs {times:?}",
            model.backend(),
            times[times.len() / 2]
        );
    }
    if model.backend() == Backend::Metal {
        model.warmup(FastStages::all(true))?;
        for _ in 0..3 {
            let start = Instant::now();
            let mut samples = 0;
            let mut first = None;
            model.stream(
                &Request::new("Good morning. Welcome to the show."),
                &Generation::default(),
                |_, pcm| {
                    first.get_or_insert(start.elapsed());
                    samples += pcm.len();
                    Ok(())
                },
            )?;
            let elapsed = start.elapsed();
            assert!(samples > 0);
            eprintln!(
                "first {:?}, {} samples, RTF {:.3}",
                first.unwrap(),
                samples,
                elapsed.as_secs_f64() * RATE as f64 / samples as f64
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires cached Breeze TTS 2 release"]
fn continuous_dialogue() -> Result<()> {
    let model = Breeze::load(&Options {
        backend: std::env::var("BREEZE_BACKEND")
            .unwrap_or_else(|_| "cpu".into())
            .parse()?,
        local_files_only: true,
        ..Default::default()
    })?;
    let mut g = Generation {
        max_new_tokens: 120,
        ..Default::default()
    };
    let references = model.codes(&[Request::new("Hi!"), Request::new("Yes.")], &g)?;
    let mut dialogue = Dialogue {
        speakers: [
            (
                "S0".into(),
                Reference {
                    transcript: "Hi!".into(),
                    codes: references[0].clone(),
                },
            ),
            (
                "S1".into(),
                Reference {
                    transcript: "Yes.".into(),
                    codes: references[1].clone(),
                },
            ),
        ]
        .into(),
        turns: vec![
            Turn {
                speaker: "S0".into(),
                text: "Ready?".into(),
                ..Default::default()
            },
            Turn {
                speaker: "S1".into(),
                text: "Yes!".into(),
                instruction: "Speak quickly.".into(),
                cfg_scale: Some(4.),
                ..Default::default()
            },
            Turn {
                speaker: "S0".into(),
                text: "Let's go.".into(),
                instruction: "Speak softly.".into(),
                cfg_scale: Some(1.),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let mut frames = Vec::new();
    let ends = model.generate_dialogue(&dialogue, &g, |turn, frame| {
        assert!(frame.iter().all(|&code| code < 2048));
        frames.push((turn, *frame));
        Ok(())
    })?;
    eprintln!("continuous turn ends {ends:?}");
    assert_eq!(ends.len(), dialogue.turns.len());
    let mut start = 0;
    for (turn, &end) in ends.iter().enumerate() {
        assert!(end > start);
        assert!(frames[start..end].iter().all(|(i, _)| *i == turn));
        start = end;
    }
    assert_eq!(start, frames.len());
    // Changing a later scale preserves all earlier frames, including the
    // first unguided turn. Stop as soon as the new guidance affects a code.
    dialogue.turns[1].cfg_scale = Some(2.);
    let mut index = 0;
    let error = model
        .generate_dialogue(&dialogue, &g, |turn, frame| {
            if turn == 0 {
                assert_eq!(frames[index], (turn, *frame));
            } else if turn == 1 && frames.get(index) != Some(&(turn, *frame)) {
                assert!(index >= ends[0]);
                return Err(native::invalid("guided turn changed"));
            }
            index += 1;
            Ok(())
        })
        .unwrap_err();
    assert_eq!(error.to_string(), "guided turn changed");
    g.max_new_tokens = dialogue.turns.len();
    let error = model
        .generate_dialogue(&dialogue, &g, |_, _| Ok(()))
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("turn 1: reached dialogue max_new_tokens")
    );
    g.max_new_tokens = 120;
    dialogue.turns.truncate(1);
    dialogue.speakers.remove("S1");
    let mut request = Request::new(&dialogue.turns[0].text);
    request.reference = Some(dialogue.speakers["S0"].clone());
    let expected = model.codes(&[request], &g)?.remove(0);
    g.max_new_tokens = expected.frames;
    let (audio, ends) = model.synthesize_dialogue(&dialogue, &g)?;
    assert_eq!(ends, [expected.frames]);
    assert_eq!(audio.samples, model.codec().decode(&expected)?.samples);
    dialogue.speakers.get_mut("S0").unwrap().codes = AudioCodes::new(2047, 16, vec![0; 2047 * 16])?;
    let error = model
        .generate_dialogue(&dialogue, &g, |_, _| panic!("exhausted context"))
        .unwrap_err();
    assert!(error.to_string().contains("2048-position context"));
    Ok(())
}

#[test]
#[ignore = "requires cached Breeze TTS 2 release"]
fn performance_and_editing() -> Result<()> {
    let model = Breeze::load(&Options {
        backend: std::env::var("BREEZE_BACKEND")
            .unwrap_or_else(|_| "cpu".into())
            .parse()?,
        local_files_only: true,
        ..Default::default()
    })?;
    let mut g = Generation {
        max_new_tokens: 120,
        cfg_scale: 2.,
        ..Default::default()
    };
    let example = |s: &str, id| -> Result<Reference> {
        Ok(Reference {
            transcript: s.into(),
            codes: AudioCodes::new(2, 16, vec![id; 32])?,
        })
    };
    let first = example("Hello.", 2)?;
    let second = example("World.", 3)?;
    let positive = example("Hi!", 4)?;
    let negative = example("Hi!", 5)?;
    let request = Request::new("Yes!")
        .with_reference(first.clone())
        .with_reference(second.clone())
        .with_performance(Performance::new(positive.clone()).with_negative(negative.clone()));
    let mut invalid_length = request.clone();
    invalid_length
        .performance
        .as_mut()
        .unwrap()
        .negative
        .as_mut()
        .unwrap()
        .codes = AudioCodes::new(1, 16, vec![0; 16])?;
    assert!(
        model
            .codes(&[invalid_length], &g)
            .unwrap_err()
            .to_string()
            .contains("equal encoded")
    );
    let short = Generation {
        max_new_tokens: 3,
        ..g.clone()
    };
    let mut reversed = request.clone();
    reversed.reference = Some(second.clone());
    reversed.additional_references = vec![first.clone()];
    let batch = model.codes(
        &[request.clone(), reversed.clone()],
        &Generation {
            backbone: Sampling {
                do_sample: false,
                ..short.backbone.clone()
            },
            depth: Sampling {
                do_sample: false,
                ..short.depth.clone()
            },
            ..short.clone()
        },
    )?;
    assert_ne!(batch[0].data, batch[1].data);
    let mut d = Dialogue {
        speakers: [("S0".into(), first)].into(),
        additional_references: [("S0".into(), vec![second])].into(),
        performances: [("up".into(), positive), ("down".into(), negative)].into(),
        turns: vec![
            Turn {
                speaker: "S0".into(),
                text: request.text.clone(),
                performance: Some("up".into()),
                negative_performance: Some("down".into()),
                ..Default::default()
            },
            Turn {
                speaker: "S0".into(),
                text: "Hello.".into(),
                cfg_scale: Some(1.),
                ..Default::default()
            },
            Turn {
                speaker: "S0".into(),
                text: "Bye.".into(),
                performance: Some("down".into()),
                instruction: "Match the pace.".into(),
                ..Default::default()
            },
        ],
    };
    // Use real generated tokens for dialogue so that the utterances terminate naturally.
    let voice = model
        .codes(
            &[Request::new("Hello.")],
            &Generation {
                max_new_tokens: 30,
                ..Default::default()
            },
        )?
        .remove(0);
    let mut request = request;
    request.reference.as_mut().unwrap().codes = voice.clone();
    d.speakers.get_mut("S0").unwrap().codes = voice;
    let start = model.codes(&[request], &short)?.remove(0);
    let take = model.generate_dialogue_session(&d, &g)?;
    assert!(take.codes().data.starts_with(&start.data));
    assert_eq!(take.turn_ends().len(), 3);
    let repeat = model.regenerate_turn(&take, &TurnEdit::new(2))?;
    assert_eq!(repeat.codes().data, take.codes().data);
    let edit = TurnEdit::new(2)
        .with_text("I see.")
        .with_performance("down")
        .with_negative_performance("up")
        .with_cfg_scale(2.)
        .with_seed(99);
    let changed = model.regenerate_turn(&take, &edit)?;
    let a = take.turn_ends()[0] * 1920;
    let b = take.turn_ends()[1] * 1920;
    let c = changed.turn_ends()[1] * 1920;
    assert_eq!(take.audio().samples[..a], changed.audio().samples[..a]);
    assert_eq!(take.audio().samples[b..], changed.audio().samples[c..]);
    assert_eq!(
        changed.turn_audio(2)?.samples,
        changed.audio().samples[a..c]
    );
    assert_ne!(take.turn_audio(2)?.samples, changed.turn_audio(2)?.samples);
    assert_eq!(
        model
            .regenerate_turn(&changed, &TurnEdit::new(2))?
            .codes()
            .data,
        changed.codes().data
    );
    let imported = model.import_dialogue_session(&d, &g, take.audio().clone(), take.turn_ends())?;
    assert_eq!(imported.audio().samples, take.audio().samples);
    assert!(model.regenerate_turn(&imported, &TurnEdit::new(0)).is_err());
    g.max_new_tokens = 1;
    assert!(
        model
            .import_dialogue_session(&d, &g, take.audio().clone(), take.turn_ends())
            .is_err()
    );
    Ok(())
}
