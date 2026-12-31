use super::*;

fn case() -> Request {
    Request {
        caption: "Clouds".into(),
        abc: false,
        ..Default::default()
    }
}

#[test]
fn generation_defaults_and_batch_overrides() -> Result<()> {
    #[cfg(feature = "metal")]
    {
        let config = Config::default();
        assert_eq!(
            (config.bits, config.draft_text, config.draft_music),
            (16, 7, 4)
        );
    }
    let base = Request::default();
    assert!(base.abc);
    assert_eq!(base.loop_depth, 2);
    assert_eq!(base.render.sampler, Sampler::Midpoint);
    assert_eq!((base.render.steps, base.render.redo), (32, 16));
    assert!(base.render.whole_song && !base.render.fixed_window);
    let jobs = base.batch_json(
        r#"[
        {"caption":"Piano","sampler":"midpoint"},
        {"caption":"Bass","abc":false,"steps":16,"streaming":true},
        {"caption":"Drums","fixed_window":true,"sampler":"euler"},
        {"caption":"Strings","whole_song":false,"steps":9,"sampler":"ab3"}
    ]"#,
    )?;
    assert!(jobs[0].abc && jobs[0].render.whole_song);
    assert_eq!(jobs[0].render.steps, 32);
    assert!(!jobs[1].abc && !jobs[1].render.whole_song && !jobs[1].render.fixed_window);
    assert_eq!(jobs[1].render.steps, 16);
    assert!(jobs[2].render.fixed_window && !jobs[2].render.whole_song);
    assert_eq!(jobs[2].render.steps, 16);
    assert!(!jobs[3].render.whole_song);
    assert_eq!(jobs[3].render.steps, 9);
    let restored = jobs[2].batch_json(r#"[{"whole_song":true}]"#)?;
    assert!(restored[0].render.whole_song && !restored[0].render.fixed_window);
    Ok(())
}

#[test]
fn reference_chat_and_instrumental() {
    let mut r = case();
    r.lyrics = "\u{feff}  [Intro] \r\n[00:04] [Guitar]\n[*]".into();
    assert_eq!(
        r.chat().unwrap(),
        "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n<|im_start|>user\n# Caption\nClouds\n\n# Lyric\n[Instrumental]\n\n\n# Reference\nnone\nuse_abc: false<|im_end|>\n<|im_start|>assistant\n"
    );
    r.lyrics = " [Verse] \r\n  Where are you? \r".into();
    r.style = vec![0, 17, 32767];
    assert!(
        r.chat()
            .unwrap()
            .contains("[Verse]\nWhere are you?\n\n\n# Reference\n<|00000|><|00017|><|32767|>")
    );
}

#[test]
fn plan_fields_and_condition() {
    let mut r = case();
    let plan =
        "<think>\nbpm: 84\ncaption: 'An open\n  sky'\nduration: 8\ntimesignature: 4\n</think>";
    let c = r.condition(plan).unwrap();
    assert_eq!(c.caption, "An open sky");
    assert_eq!(c.duration, 30.);
    let [prompt, lyrics] = c.text();
    assert!(prompt.ends_with(
        "- bpm: 84\n- timesignature: 4\n- keyscale: N/A\n- duration: 30 seconds\n<|endoftext|>\n"
    ));
    assert_eq!(lyrics, "# Languages\nzxx\n\n# Lyric\n<|endoftext|>\n");
    r.duration = Some(2.1);
    r.language = Some("no".into());
    assert_eq!(r.condition(plan).unwrap().duration, 2.1);
    assert_eq!(r.condition(plan).unwrap().language, "no");
    assert_eq!(
        options::rewrite(plan, "caption", "Sky", true),
        "<think>\nbpm: 84\ncaption: Sky\n"
    );
    assert_eq!(
        options::rewrite(plan, "keyscale", "D minor", false),
        plan.replace("timesignature:", "keyscale: D minor\ntimesignature:")
    );
    assert!(
        r.condition("<think>\nduration: 4\nduration: 5\n</think>")
            .is_err()
    );
}

#[test]
fn vocal_language_follows_words_and_plan() {
    let mut condition = Condition {
        lyrics: "[Opening] [Chorus]".into(),
        language: "es, en".into(),
        ..Condition::default()
    };
    assert_eq!(condition.vocal_language(), "zxx");
    condition.lyrics =
        "[Verse]\nこの街には小さな青い家があります。今日はとても良い天気です。".into();
    assert_eq!(condition.vocal_language(), "es");
    condition.language = "unknown".into();
    #[cfg(feature = "metal")]
    assert_eq!(condition.vocal_language(), "ja");
}

#[test]
fn score_overrides() {
    let m = options::score_fields("X:1\nM:6/8\nL:1/8\nQ:3/8=60\nK:Bbm\n");
    assert_eq!(m["bpm"], "90");
    assert_eq!(m["timesignature"], "6");
    assert_eq!(m["keyscale"], "B♭ minor");
}

#[test]
fn budgets_and_input_boundaries() {
    for (seconds, count) in [(0.08, 2), (1.039, 25), (600., 15000)] {
        let r = Request {
            duration: Some(seconds),
            ..case()
        };
        r.validate().unwrap();
        assert_eq!(r.budget(), count);
    }
    for seconds in [0.079, 600.1, f64::NAN, f64::INFINITY] {
        assert!(
            Request {
                duration: Some(seconds),
                ..case()
            }
            .validate()
            .is_err()
        );
    }
    assert!(
        Request {
            prefix: vec![32768],
            ..case()
        }
        .validate()
        .is_err()
    );
    assert!(
        Request {
            keyscale: Some("C\n</think>".into()),
            ..case()
        }
        .validate()
        .is_err()
    );
    assert!(
        Request {
            loop_depth: 4,
            ..case()
        }
        .validate()
        .is_err()
    );
    assert!(
        Request {
            caption: "語".repeat(4097),
            ..case()
        }
        .validate()
        .is_err()
    );
    assert!(validate_latent(&[f32::NAN; 128]).is_err());
    assert!(validate_latent(&[0.; 129]).is_err());
    assert!(validate_tokens(&[1; 15001]).is_err());
    assert!(validate_tokens(&[0, 32767]).is_ok());
}

#[test]
fn sampling_penalty_top_k_and_ties() {
    let s = Sampling {
        top_k: 1,
        penalty: 2.,
        ..Sampling::MUSIC
    };
    let mut rng = Random::new(42);
    assert_eq!(s.sample(vec![5., 5., 4.], &[], 3, &mut rng), 3);
    assert_eq!(s.sample(vec![5., 2., 1.], &[3, 3], 3, &mut rng), 4);
    assert_eq!(s.sample(vec![-2., -3.], &[0], 0, &mut rng), 1);
    let s = Sampling {
        top_p: 0.01,
        ..Sampling::PLAN
    };
    for _ in 0..30 {
        assert_eq!(s.sample(vec![1., 2., 3.], &[], 0, &mut rng), 2);
    }
    let mut first = Random::new(1);
    let mut second = Random::new(1);
    for _ in 0..100 {
        assert_eq!(first.normal(), second.normal());
    }
}

#[test]
fn integration_order_and_evaluations() {
    for (sampler, calls, expected) in [
        (Sampler::Midpoint, 8, 0.5),
        (Sampler::Ab3, 5, 0.5),
        (Sampler::Euler, 4, 0.375),
    ] {
        let o = Render {
            steps: 4,
            sampler,
            ..Default::default()
        };
        let mut count = 0;
        let mut steps = Vec::new();
        let x = solver::integrate(
            vec![1.],
            &o,
            1.,
            |step| steps.push(step),
            |_, time, _| {
                count += 1;
                Ok(vec![time])
            },
        )
        .unwrap();
        assert_eq!(steps, [1, 2, 3, 4]);
        assert_eq!(count, calls);
        assert!((x[0] - expected).abs() < 1e-6);
    }
}

#[test]
fn guidance_is_orthogonal_and_midpoint_does_not_commit() {
    let mut v = vec![1.; 256];
    let mut null = vec![0.; 256];
    null[128] = 2.;
    let mut memory = vec![0.; 256];
    solver::guide(&mut v, &null, &mut memory, 2., true);
    assert_eq!((v[0], v[128], v[1]), (2., 0., 1.));
    assert!(memory.iter().all(|&v| v == 0.));
    solver::guide(&mut v, &null, &mut memory, 2., false);
    assert_eq!(memory[0], 2.);
}

#[test]
fn wav_header_and_silence() -> Result<()> {
    let path = std::env::temp_dir().join(format!("ace-silence-{}.wav", std::process::id()));
    save_audio(&path, &Tensor::zeros(1920, 2), true)?;
    let bytes = std::fs::read(&path)?;
    std::fs::remove_file(path)?;
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(&bytes[20..24], &[1, 0, 2, 0]);
    assert_eq!(&bytes[24..28], &48000u32.to_le_bytes());
    assert_eq!(&bytes[34..36], &24u16.to_le_bytes());
    assert_eq!(bytes.len(), 44 + 1920 * 6);
    assert!(bytes[44..].iter().all(|&b| b == 0));
    Ok(())
}

#[cfg(feature = "metal")]
#[test]
fn rejects_cpu_before_checkpoint_access() {
    assert!(
        Model::new(Config {
            backend: Backend::Cpu,
            ..Default::default()
        })
        .is_err()
    );
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "requires cached Flash release and Metal"]
fn end_to_end() -> Result<()> {
    let mut model = Model::new(Config {
        bits: 4,
        draft_text: 0,
        draft_music: 0,
        local_files_only: true,
        ..Default::default()
    })?;
    let r = Request {
        caption: "Muted piano, brushed drums".into(),
        duration: Some(1.),
        no_end: true,
        seed: 123,
        render: Render {
            steps: 3,
            ..Default::default()
        },
        ..case()
    };
    let messages = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let log = messages.clone();
    model.set_progress_handler(move |line| log.borrow_mut().push(line.to_owned()));
    let mut prefix = Vec::new();
    let song = model.generate_with_progress(&r, |plan, score, ids| {
        assert!(plan.contains("caption:") && score.is_none());
        assert!(ids.starts_with(&prefix));
        prefix = ids.to_vec();
        Ok(())
    })?;
    assert_eq!(prefix, song.composition.tokens);
    assert_eq!(song.composition.tokens.len(), 25);
    assert_eq!(song.latent.len(), 25 * 128);
    assert_eq!((song.audio.rows, song.audio.cols), (48000, 2));
    assert!(song.audio.finite() && song.audio.data.iter().any(|x| x.abs() > 1e-4));
    model.clear_progress_handler();
    let log = messages.borrow();
    let mut lines = log.iter();
    for stage in [
        "Loading Q4",
        "Plan pass",
        "Music complete • 25/25 tokens",
        "Diffusion step 3/3",
        "Decoding audio chunk 1/1",
    ] {
        assert!(lines.any(|line| line.starts_with(stage)), "{log:?}");
    }
    assert_eq!(model.decode(&song.latent)?.data, song.audio.data);
    Ok(())
}

#[cfg(feature = "metal")]
pub(super) fn fixture(name: &str, values: &[f32]) {
    if let Ok(dir) = std::env::var("ACE_FIXTURES") {
        let prefix = if name != "logits" && std::env::var_os("ACE_LONG").is_some() {
            "long-"
        } else {
            ""
        };
        let data = std::fs::read(format!("{dir}/{prefix}ace-{name}.f32")).unwrap();
        assert_eq!(data.len(), values.len() * 4);
        let (mut energy, mut error) = (0., 0.);
        for (word, &v) in data.as_chunks::<4>().0.iter().zip(values) {
            let x = f32::from_le_bytes(*word);
            energy += x * x;
            error += (x - v) * (x - v);
        }
        let snr = 10. * (energy / error).log10();
        eprintln!("{name} SNR {snr} dB");
        assert!(
            snr > match name {
                "logits" => 20.,
                "latent" => 25.,
                _ => 35.,
            }
        );
    } else if name == "logits" {
        assert!((values[248068] - 31.125).abs() < 1.);
    } else if std::env::var_os("ACE_LONG").is_none() {
        // MLX, sin(0.123*i) input, every 160th latent or 4800th PCM value.
        let (stride, tol, expected) = if name == "latent" {
            (
                160,
                0.06,
                [
                    -0.39355, 0.6689, 0.16977, 0.34758, 0.01879, 0.14502, -0.12092, 0.20526,
                    -0.3339, 0.71969,
                ],
            )
        } else {
            (
                4800,
                0.003,
                [
                    -0.025164, 0.136548, 0.021852, -0.017822, 0.049083, -0.027359, -0.029268,
                    -0.008923, 0.002992, 0.066052,
                ],
            )
        };
        for (i, target) in expected.into_iter().enumerate() {
            assert!(
                (values[stride * i] - target).abs() < tol,
                "{name} index {i} was {}",
                values[stride * i]
            );
        }
    }
}

#[cfg(feature = "metal")]
pub(super) fn input_fixture(name: &str, len: usize) -> Vec<f32> {
    if let Ok(dir) = std::env::var("ACE_FIXTURES") {
        let prefix = if name != "logits" && std::env::var_os("ACE_LONG").is_some() {
            "long-"
        } else {
            ""
        };
        let data = std::fs::read(format!("{dir}/{prefix}ace-{name}.f32")).unwrap();
        assert_eq!(data.len(), len * 4);
        data.as_chunks::<4>()
            .0
            .iter()
            .map(|x| f32::from_le_bytes(*x))
            .collect()
    } else {
        (0..len).map(|i| (i as f32 * 0.123).sin()).collect()
    }
}

#[test]
fn prepared_references_do_not_consume_song_budget() -> Result<()> {
    let mut r = Request {
        style: vec![7, 42],
        style_slot: false,
        style_turn: true,
        voice: Some(Voice {
            tokens: vec![13; 150],
            latent: vec![0.; 150 * 128],
            lyrics: "Come along".into(),
        }),
        lyrics: "Through the clouds".into(),
        duration: Some(8.),
        plan_caption: Some("Mist".into()),
        plan_caption_prompt: true,
        ..case()
    };
    r.validate()?;
    assert_eq!(r.budget(), 200);
    let chat = r.chat()?;
    assert!(chat.contains("<|00007|><|00042|><|im_end|>\n<|im_start|>user\n# Caption\nClouds"));
    assert!(chat.contains("[Verse]\nCome along\n\nThrough the clouds"));
    assert!(chat.contains("use_abc: true"));
    let mut silent = r.clone();
    silent.lyrics = "[Instrumental]".into();
    assert!(silent.validate().is_err());
    let prompt = r.stage_chat(true, false)?;
    assert!(!prompt.contains("<|00042|>"));
    assert!(prompt.contains("# Caption\nMist"));
    assert_eq!(r.condition("duration: 8")?.duration, 14.);
    r.voice.as_mut().unwrap().tokens.pop();
    assert!(r.validate().is_err());
    assert!(case().condition("duration: -1").is_err());
    Ok(())
}

#[test]
fn abc_controls_precede_the_first_note() -> Result<()> {
    let r = Request {
        bpm: Some(90.),
        timesignature: Some("6".into()),
        keyscale: Some("B♭ minor".into()),
        ..case()
    };
    let opening = options::score_opening(&r, |prompt, attempt| {
        assert!(prompt.ends_with("M:6/8\n"));
        Ok(if attempt == 0 { "unexpected" } else { "L:1/16" }.into())
    })?;
    assert!(opening.starts_with("X:1\nT:\nM:6/8\nL:1/16\nQ:1/4=90\nV: Vocal"));
    assert!(opening.ends_with("K:Bbm\n"));
    assert!(options::score_opening(&case(), |_, _| unreachable!())?.is_empty());
    Ok(())
}

#[cfg(feature = "metal")]
fn check_array(key: &str, values: &[f32], minimum: f64) {
    if let Ok(path) = std::env::var("ACE_AUDIO_FIXTURES") {
        let data = std::fs::read(format!("{path}/{key}.f32")).unwrap();
        assert_eq!(values.len() * 4, data.len());
        let mut energy = 0.;
        let mut error = 0.;
        for (word, &v) in data.as_chunks::<4>().0.iter().zip(values) {
            let x = f32::from_le_bytes(*word) as f64;
            energy += x * x;
            error += (x - v as f64).powi(2);
        }
        let db = 10. * (energy / error).log10();
        eprintln!("{key} SNR {db}");
        assert!(db >= minimum);
    } else {
        let first = match key {
            "enc" => [
                0.37017635,
                -0.09030999,
                0.275547,
                -0.39868522,
                0.2017283,
                -0.3339007,
            ],
            "filtered" => [
                0.01184242, 0.01184241, 0.01332761, 0.0133276, 0.01662413, 0.01662412,
            ],
            _ => unreachable!(),
        };
        for (&v, x) in values.iter().zip(first) {
            assert!((v - x).abs() < 0.001);
        }
    }
}
#[cfg(feature = "metal")]
fn recording() -> Tensor {
    let data = if std::env::var_os("ACE_AUDIO_FIXTURES").is_some() {
        input_recording()
    } else {
        (0..96000)
            .map(|i| ((i / 2) as f32 * 0.04).sin() * 0.125)
            .collect()
    };
    Tensor::from_vec(data.len() / 2, 2, data).unwrap()
}
#[cfg(feature = "metal")]
fn input_recording() -> Vec<f32> {
    std::fs::read(format!(
        "{}/input.f32",
        std::env::var("ACE_AUDIO_FIXTURES").unwrap()
    ))
    .unwrap()
    .as_chunks::<4>()
    .0
    .iter()
    .map(|w| f32::from_le_bytes(*w))
    .collect()
}
#[cfg(feature = "metal")]
#[test]
#[ignore = "requires cached MS2, decoder and Metal"]
fn audio_import() -> Result<()> {
    let mut model = Model::new(Config {
        local_files_only: true,
        ..Default::default()
    })?;
    let start = std::time::Instant::now();
    let z = model.encode_latent(&recording())?;
    eprintln!("encoded {:?} {:?}", start.elapsed(), &z[..6]);
    assert_eq!(z.len(), 25 * 128);
    check_array("enc", &z, 35.);
    Ok(())
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "requires cached BF16 Flash, audio tokenizer and Metal"]
fn audio_tokenizer() -> Result<()> {
    let mut model = Model::new(Config {
        local_files_only: true,
        ..Default::default()
    })?;
    let z = if std::env::var_os("ACE_AUDIO_FIXTURES").is_some() {
        std::fs::read(format!("{}/enc.f32", std::env::var("ACE_AUDIO_FIXTURES")?))?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| f32::from_le_bytes(*w))
            .collect::<Vec<_>>()
    } else {
        (0..3200).map(|i| (i as f32 * 0.123).sin()).collect()
    };
    let got = model.tokenize(&z, "", "")?;
    eprintln!("codes {got:?}");
    assert_eq!(got.len(), 25);
    let expected = if std::env::var_os("ACE_AUDIO_FIXTURES").is_some() {
        [
            9900, 17367, 9571, 13671, 21138, 24862, 21810, 1650, 14926, 4957, 13671, 6184, 7292,
            23607, 14903, 5715, 5715, 5715, 14929, 7588, 14929, 31790, 24697, 31421, 31759,
        ]
    } else {
        [
            18884, 30217, 15930, 17367, 17748, 17367, 17748, 17367, 17748, 17367, 13043, 17367,
            13043, 17367, 12066, 28266, 20682, 28266, 20682, 28266, 20682, 28266, 20682, 28266,
            20682,
        ]
    };
    assert!(got.iter().zip(expected).filter(|(a, b)| **a == *b).count() >= 22);
    Ok(())
}
#[cfg(feature = "metal")]
#[test]
#[ignore = "requires cached hiss filter and Metal"]
fn audio_filter() -> Result<()> {
    let mut model = Model::new(Config {
        local_files_only: true,
        ..Default::default()
    })?;
    let x = recording();
    assert_eq!(model.filter(&x, 0.)?.data, x.data);
    let start = std::time::Instant::now();
    let y = model.filter(&x, 0.7)?;
    eprintln!("filter {:?} {:?}", start.elapsed(), &y.data[..6]);
    assert!(y.finite() && y.data != x.data);
    check_array("filtered", &y.data, 35.);
    Ok(())
}

#[test]
fn speculative_rejection_resamples_only_missing_mass() {
    let mut rng = Random::new(42);
    let dist = |a, b| Sampling::PLAN.distribution(vec![a, b], &[], 42);
    let target = dist(0., 1.);
    let proposal = dist(1., 0.);
    let mut rejected = 0;
    for _ in 0..256 {
        assert_eq!(target.verify(&target, 42, &mut rng), None);
        if let Some(token) = target.verify(&proposal, 42, &mut rng) {
            assert_eq!(token, 43);
            rejected += 1;
        }
    }
    assert!((120..200).contains(&rejected));
    assert_eq!(dist(10., 0.).verify(&dist(0., 10.), 43, &mut rng), Some(42));
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "requires Metal"]
fn sparse_top_k_matches_dense_sampling() -> Result<()> {
    let g = gpu::Gpu::new()?;
    let n = 32801;
    let mut scores = vec![-30.; n * 2];
    for (i, row) in scores.chunks_exact_mut(n).enumerate() {
        row[..33].fill(80.);
        for j in (33..n).step_by(17) {
            row[j] = ((j * 13 + i) % 37) as f32 - 15.;
        }
        row[n - 1] = 45.;
    }
    let input = g.bf(&scores)?;
    for k in [1, 30, 100, 1000] {
        let s = Sampling {
            top_k: k,
            ..Sampling::MUSIC
        };
        let history = [n - 1, n - 1, n - 1, 33, 33, 77];
        let sparse = g.candidates(&input, 2, n, k + 33 + s.window)?;
        for (mut candidates, raw) in sparse.into_iter().zip(scores.chunks_exact(n)) {
            let mut masked = raw.to_vec();
            masked[..33].fill(f32::NEG_INFINITY);
            candidates.retain(|&(id, _)| id >= 33);
            let full = s.distribution(masked, &history, 0);
            let pruned = s.sparse(candidates, &history, 0);
            let (mut a, mut b) = (Random::new(27), Random::new(27));
            for _ in 0..500 {
                assert_eq!(full.draw(&mut a), pruned.draw(&mut b));
            }
        }
    }
    Ok(())
}

#[test]
fn score_prefix_requires_a_completed_bar_or_key() {
    for (prefix, valid) in [
        ("X:1\nK:C\n", true),
        ("K:D\nA2|", true),
        ("K:C\nC", false),
        ("K:D\nA|</abc>|", false),
        ("A|", false),
    ] {
        let req = Request {
            abc: true,
            score_prefix: Some(prefix.into()),
            ..case()
        };
        assert_eq!(req.validate().is_ok(), valid);
    }
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "requires Metal, Flash and DSpark"]
fn batch_queue_retires_rows_and_retains_prefixes() -> Result<()> {
    let jobs: Vec<_> = [8, 23, 15, 30, 4]
        .into_iter()
        .enumerate()
        .map(|(i, n)| Request {
            caption: format!("Soft piano variation {i}"),
            duration: Some(n as f64 / 25.),
            seed: i as u64 + 23,
            prefix: vec![77 + i, 90],
            no_end: true,
            plan: Some(
                "bpm: 90\ncaption: Piano\nduration: 30\nkeyscale: G major\ntimesignature: 4".into(),
            ),
            ..case()
        })
        .collect();
    for draft in [0, 4] {
        let mut model = Model::new(Config {
            local_files_only: true,
            bits: 4,
            draft_text: 0,
            draft_music: draft,
            ..Default::default()
        })?;
        assert!(model.compose_batch(&jobs, 5).is_err());
        let mut prefixes = vec![vec![]; jobs.len()];
        let results = model.compose_batch_with_progress(&jobs, 4, |i, _, _, tokens| {
            assert!(tokens.starts_with(&prefixes[i]));
            prefixes[i] = tokens.to_vec();
            Ok(())
        })?;
        assert_eq!(results.len(), jobs.len());
        for (i, c) in results.iter().enumerate() {
            assert_eq!(c.tokens, prefixes[i]);
            assert!(c.tokens.starts_with(&jobs[i].prefix));
            assert_eq!(c.tokens.len(), jobs[i].budget());
            validate_tokens(&c.tokens)?;
        }
        let mut reverse = jobs[..4].to_vec();
        reverse.reverse();
        for (a, b) in model
            .compose_batch(&reverse, 4)?
            .iter()
            .zip(results[..4].iter().rev())
        {
            assert_eq!(a.tokens, b.tokens);
        }
        let stopped = model.compose_batch_with_progress(&jobs, 4, |_, _, _, ids| {
            if ids.len() > 2 {
                return Err(native::invalid("stopped by caller"));
            }
            Ok(())
        });
        assert!(
            stopped
                .unwrap_err()
                .to_string()
                .contains("stopped by caller")
        );
        assert_eq!(
            model.compose_batch(&jobs[4..], 1)?[0].tokens,
            results[4].tokens
        );
    }
    Ok(())
}
