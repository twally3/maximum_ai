//! Speculative workloads. Keep model loading and tokenization
//! outside the timer, create a fresh cache and synchronize each measured run.
use super::*;
use std::time::Instant;

fn prompt(name: &str, stage: Stage) -> Result<String> {
    let caption = match name {
        "piano" => "Sparse brushed drums and soft piano",
        "vocal" => "Quiet downtempo synth pop, clear female voice, soft electric piano",
        "strings" => "Cello and violin in a slow waltz, chamber music",
        "long" => "Soul ballad with a choir and strings",
        "electro" => "Fast syncopated drum and bass with distorted synths",
        _ => return Err(invalid("Unknown benchmark prompt")),
    };
    let lyrics = match name {
        "vocal" => {
            "[Verse]\nWe drew the sky on a scrap of paper\nFolded the stars and sent them away"
                .into()
        }
        "long" => "[Chorus]\nAnother window opens on the river\nCarry the morning to the sea\n"
            .repeat(12)
            .trim()
            .into(),
        _ => String::new(),
    };
    let mut chat = Request {
        caption: caption.into(),
        lyrics,
        abc: stage == Stage::Score,
        ..Default::default()
    }
    .chat()?;
    if stage != Stage::Plan {
        chat.push_str(&format!("<think>\nbpm: 86\ncaption: {caption}\nduration: 30\nkeyscale: G major\ntimesignature: 4\n</think>"));
        chat.push_str(if stage == Stage::Score {
            "\n<abc>\n"
        } else {
            "\n\n"
        });
    }
    Ok(chat)
}

#[test]
#[ignore = "requires Metal, DSpark and all three target checkpoints"]
fn speculative_matrix() -> Result<()> {
    let cache = checkpoints::Cache::workspace(true)?;
    let files = cache.pinned_files(&releases::RELEASE, std::path::Path::new(releases::ID))?;
    let cases = std::env::var("ACE_CASES").unwrap_or_default();
    let runs = std::env::var("ACE_RUNS")
        .ok()
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(6);
    assert!(runs >= 2);
    let mut done = 0;
    for bits in [4, 8, 16] {
        let g = Gpu::new()?;
        let mut loaded = None;
        for line in include_str!("../../bench/cases.tsv")
            .lines()
            .filter(|s| !s.starts_with('#'))
        {
            let fields: Vec<_> = line.split_ascii_whitespace().collect();
            let [tag, b, depth, kind, seed, cap, n, temp, k, top_p, name] = fields.as_slice()
            else {
                return Err(invalid("Invalid benchmark row"));
            };
            if b.parse::<usize>()? != bits
                || (!cases.is_empty() && !cases.split(',').any(|c| c == *tag))
            {
                continue;
            }
            let stage = match *kind {
                "plan" => Stage::Plan,
                "abc" => Stage::Score,
                "music" => Stage::Music,
                _ => unreachable!(),
            };
            let count = cap.parse::<usize>()?;
            assert!((1..=8).contains(&count));
            let limit = n.parse::<usize>()?;
            let mut r = Request {
                seed: seed.parse()?,
                loop_depth: depth.parse()?,
                no_end: true,
                ..Default::default()
            };
            let s = match stage {
                Stage::Music => &mut r.music_sampling,
                Stage::Plan => &mut r.plan_sampling,
                _ => &mut r.score_sampling,
            };
            s.temperature = temp.parse()?;
            s.top_k = k.parse()?;
            s.top_p = top_p.parse()?;
            if loaded.is_none() {
                let mut lm = Language::load(&g, &files, bits)?;
                lm.load_draft(&g, &files, count, count)?;
                loaded = Some(lm);
            }
            let lm = loaded.as_mut().unwrap();
            let d = lm.drafter.as_mut().unwrap();
            d.music = count;
            d.text = count;
            let ids = lm.tok.encode(&prompt(name, stage)?)?;
            for trial in 0..runs {
                let mut rng = Random::new(r.seed + 1009 * trial.saturating_sub(1) as u64);
                g.wait()?;
                let t = Instant::now();
                let mut session = Generation::new(&g, lm, &r, ids.len() + limit, stage)?;
                let mut out = Vec::with_capacity(limit);
                let mut rounds = 0;
                for _ in 0..limit {
                    let input = if out.is_empty() {
                        &ids[..]
                    } else {
                        &out[out.len() - 1..]
                    };
                    let old = session.cache.pos;
                    let token = session.next(&g, input, &out, &mut rng)?;
                    rounds += usize::from(old != session.cache.pos);
                    out.push(token);
                }
                g.wait()?;
                let elapsed = t.elapsed().as_secs_f64() * 1000.;
                eprintln!(
                    "BENCH {tag} {trial} {} {} {rounds} {elapsed:.4}",
                    ids.len(),
                    out.len()
                );
                assert_eq!(session.cache.pos, ids.len() + limit - 1);
                let (base, width) = stage.range();
                assert!(
                    out.iter().all(|&i| (base..base + width).contains(&i)
                        && (stage != Stage::Music || i >= MUSIC))
                );
            }
            done += 1;
        }
    }
    assert_ne!(done, 0);
    Ok(())
}

// Compact regression fixtures from the reference tokenizer and prompt
// builder. Include the exact ordering of the IDs, not just their count.
#[test]
#[ignore = "requires cached Flash tokenizer"]
fn reference_prompts() -> Result<()> {
    let cache = checkpoints::Cache::workspace(true)?;
    let files = cache.pinned_files(&releases::RELEASE, std::path::Path::new(releases::ID))?;
    let tok = Tokenizer::load(&files.file("lm-mlx-4bit/tokenizer.json")?)?;
    for (name, stage, len, expected) in [
        ("electro", Stage::Plan, 60, 0xcc6a31e4959e0641),
        ("long", Stage::Plan, 293, 0xf8a7ee995edc038c),
        ("piano", Stage::Score, 98, 0xa7e80e0d0db38157),
        ("vocal", Stage::Score, 130, 0x2777cb4d391ebf0a),
        ("electro", Stage::Score, 108, 0xaca495963700422c),
        ("long", Stage::Score, 338, 0x2285001047dc71e0),
        ("piano", Stage::Plan, 55, 0x1593566751b4b641),
        ("vocal", Stage::Plan, 80, 0xcda780f228aece34),
        ("strings", Stage::Plan, 62, 0x29f5bb61b0847684),
        ("strings", Stage::Score, 112, 0x32c4a23dcdcf7009),
        ("piano", Stage::Music, 94, 0x49d9d1cd6e05db27),
        ("vocal", Stage::Music, 126, 0xe69d3726fc0009fc),
        ("strings", Stage::Music, 108, 0xeaba98a22c77127b),
        ("electro", Stage::Music, 104, 0xe7f71c9c3146525e),
        ("long", Stage::Music, 334, 0x38ca71577ec60470),
    ] {
        let ids = tok.encode(&prompt(name, stage)?)?;
        let check = ids.iter().fold(0u64, |acc, &id| {
            acc.wrapping_mul(31).wrapping_add(id as u64)
        });
        assert_eq!((ids.len(), check), (len, expected), "{name}");
    }
    Ok(())
}

#[test]
#[ignore = "requires Metal and all three target checkpoints"]
fn speculative_matrix_logits() -> Result<()> {
    // MLX top IDs (relative to the start of the music vocabulary) and logits
    // before and after a fixed five-position verification forward.
    let reference = [
        [
            [(18884, 19.), (18119, 13.6875)],
            [(8830, 19.625), (18119, 12.25)],
            [(8830, 19.875), (23083, 12.)],
        ],
        [
            [(20121, 18.75), (18119, 13.6875)],
            [(20121, 19.125), (18119, 12.4375)],
            [(20121, 19.25), (18119, 11.8125)],
        ],
        [
            [(20121, 18.75), (18119, 13.75)],
            [(20121, 19.), (18119, 12.5625)],
            [(20121, 19.125), (28531, 11.875)],
        ],
    ];
    let cache = checkpoints::Cache::workspace(true)?;
    let files = cache.pinned_files(&releases::RELEASE, std::path::Path::new(releases::ID))?;
    let block = [256907, 254322, 257648, 280099, 260288];
    for (bits, targets) in [4, 8, 16].into_iter().zip(reference) {
        let g = Gpu::new()?;
        let lm = Language::load(&g, &files, bits)?;
        let ids = lm.tok.encode(&prompt("piano", Stage::Music)?)?;
        for (depth, expected) in (1..=3).zip(targets) {
            let mut state = State::allocate(&g, depth, ids.len() + block.len(), 4)?;
            let prefill = lm.logits(&g, &mut state, &ids, Stage::Music)?;
            state.verifying = true;
            let x = lm.weights.embed(&g, "embed_tokens", &block, 2048)?;
            let h = lm.hidden(&g, &mut state, x, block.len())?;
            let (base, n) = Stage::Music.range();
            let all =
                lm.weights
                    .project(&g, &h, [block.len(), 2048, n], "embed_tokens", base, 0)?;
            let last = g.read(&all, n * (block.len() - 1), n, false)?;
            for (i, (id, value)) in expected.into_iter().enumerate() {
                let logits = if i == 0 { &prefill } else { &last };
                let row = &logits[MUSIC - base..];
                let best = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let rank = 1 + row.iter().filter(|&&x| x > row[id]).count();
                eprintln!(
                    "{bits}/{depth}/{i} MLX winner {id} {value}, Rust {} rank {rank} peak {best}",
                    row[id]
                );
                if let Some(dir) = std::env::var_os("ACE_LOGIT_FIXTURES") {
                    let data = std::fs::read(
                        std::path::Path::new(&dir).join(format!("{bits}-{depth}-{i}.f32")),
                    )?;
                    assert_eq!(data.len(), 4 * row.len());
                    let mut signal = 0.;
                    let mut error = 0.;
                    for (&v, &bytes) in row.iter().zip(data.as_chunks::<4>().0) {
                        let x = f32::from_le_bytes(bytes) as f64;
                        signal += x * x;
                        error += (x - v as f64).powi(2);
                    }
                    let snr = 10. * (signal / error).log10();
                    eprintln!("music SNR {snr:.2} dB");
                    assert!(snr > 30.);
                }
                assert!((row[id] - value).abs() < 1. && best - row[id] < 1.);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Metal, DSpark and all three target checkpoints"]
fn speculative_matrix_batches() -> Result<()> {
    let cache = checkpoints::Cache::workspace(true)?;
    let files = cache.pinned_files(&releases::RELEASE, std::path::Path::new(releases::ID))?;
    let cases = std::env::var("ACE_CASES").unwrap_or_default();
    let runs = std::env::var("ACE_RUNS")
        .ok()
        .map(|v| v.parse::<usize>())
        .transpose()?
        .unwrap_or(4);
    let mut done = 0;
    for bits in [4, 8, 16] {
        let g = Gpu::new()?;
        let mut loaded = None;
        for line in include_str!("../../bench/batches.tsv")
            .lines()
            .filter(|s| !s.starts_with('#'))
        {
            let f: Vec<_> = line.split_whitespace().collect();
            let [tag, b, depth, kind, limit, width, tier] = f.as_slice() else {
                panic!()
            };
            if b.parse::<usize>()? != bits
                || !cases.is_empty() && !cases.split(',').any(|c| c == *tag)
            {
                continue;
            }
            let limit = limit.parse::<usize>()?;
            let width = width.parse::<usize>()?;
            let stage = match *kind {
                "plan" => Stage::Plan,
                "abc" => Stage::Score,
                "music" => Stage::Music,
                _ => unreachable!(),
            };
            let mut r = Request {
                loop_depth: depth.parse()?,
                ..Default::default()
            };
            if *tier == "max" {
                r.music_sampling.top_k = 1000;
            }
            if *tier == "wide" {
                r.music_sampling.temperature = 1.1;
                r.music_sampling.top_k = 150;
                r.music_sampling.top_p = 0.98;
            }
            if loaded.is_none() {
                let mut lm = Language::load(&g, &files, bits)?;
                lm.load_draft(&g, &files, 7, 4)?;
                loaded = Some(lm);
            }
            let lm = loaded.as_ref().unwrap();
            let prompts = (0..width)
                .map(|i| {
                    lm.tok.encode(&prompt(
                        ["piano", "vocal", "strings", "electro", "long"][i % 5],
                        stage,
                    )?)
                })
                .collect::<Result<Vec<_>>>()?;
            for trial in 0..runs {
                let seed = 42 + 1009 * trial.saturating_sub(1) as u64;
                let mut lengths = vec![0; width];
                g.wait()?;
                let t = Instant::now();
                for (group, chunk) in prompts.chunks(4).enumerate() {
                    let mut active = Vec::new();
                    for (j, input) in chunk.iter().enumerate() {
                        let index = group * 4 + j;
                        let budget = if *tier == "mixed" {
                            [limit / 4, limit, limit / 2, limit * 3 / 4][j]
                        } else {
                            limit
                        };
                        let s = Generation::new(&g, lm, &r, input.len() + budget, stage)?;
                        active.push(draft::Row::start(
                            s,
                            &g,
                            input,
                            vec![],
                            seed + index as u64,
                            index,
                            chunk.len(),
                        )?);
                    }
                    loop {
                        active.retain_mut(|r| {
                            let finished = r.drain(|_, id| {
                                matches!(id, END | 248046) || stage == Stage::Plan && id == 248069
                            });
                            if finished {
                                lengths[r.index] = r.ids.len();
                            }
                            !finished
                        });
                        if active.is_empty() {
                            break;
                        }
                        draft::Row::advance(&g, &mut active)?;
                    }
                }
                g.wait()?;
                let ms = t.elapsed().as_secs_f64() * 1e3;
                eprintln!(
                    "BATCH {tag} {trial} {} {} {ms:.4} {lengths:?}",
                    prompts.iter().map(Vec::len).sum::<usize>(),
                    lengths.iter().sum::<usize>()
                );
            }
            g.clear();
            done += 1;
        }
    }
    assert_ne!(done, 0);
    Ok(())
}

#[test]
#[ignore = "requires Metal and the cached 4-bit target"]
fn batch_verification_preserves_independent_caches() -> Result<()> {
    let cache = checkpoints::Cache::workspace(true)?;
    let files = cache.pinned_files(&releases::RELEASE, std::path::Path::new(releases::ID))?;
    let g = Gpu::new()?;
    let lm = Language::load(&g, &files, 4)?;
    let tower = Tower {
        g: &g,
        w: &lm.weights,
        prefix: "",
        width: 2048,
        offset: lm.offset,
        audio: None,
    };
    let mut states = Vec::new();
    let mut singles = Vec::new();
    for name in ["piano", "vocal", "strings", "electro"] {
        let ids = lm.tok.encode(&prompt(name, Stage::Music)?)?;
        for collection in [&mut states, &mut singles] {
            let mut s = State::allocate(&g, 2, ids.len() + 20, 3)?;
            lm.logits(&g, &mut s, &ids, Stage::Music)?;
            collection.push(s);
        }
    }
    // Exercise all four acceptance lengths and both recurrent banks. Change
    // the order and retire one row between rounds, leaving unequal KV lengths.
    for (turn, order) in [[0, 1, 2, 3].as_slice(), &[2, 0, 3], &[3, 2]]
        .iter()
        .enumerate()
    {
        let tokens: Vec<_> = order
            .iter()
            .flat_map(|i| (0..4).map(move |j| MUSIC + 500 * turn + 10 * i + j))
            .collect();
        let input = lm.weights.embed(&g, "embed_tokens", &tokens, 2048)?;
        let mut indexed: Vec<_> = states.iter_mut().map(Some).collect();
        let mut batch: Vec<_> = order.iter().map(|&i| indexed[i].take().unwrap()).collect();
        for s in &mut batch {
            s.verifying = true;
        }
        let h = tower.forward(
            input,
            tokens.len(),
            "norm.weight",
            Some((&mut batch, &lm.boundary)),
        )?;
        for (j, &i) in order.iter().enumerate() {
            let single = &mut singles[i];
            let pos = single.pos;
            single.verifying = true;
            let input = lm
                .weights
                .embed(&g, "embed_tokens", &tokens[j * 4..j * 4 + 4], 2048)?;
            let independent = lm.hidden(&g, single, input, 4)?;
            let expected = g.read(&independent, 0, 4 * 2048, false)?;
            let actual = g.read(&h, j * 4 * 2048, 4 * 2048, false)?;
            let signal = expected.iter().map(|v| v * v).sum::<f32>();
            let error = expected
                .iter()
                .zip(&actual)
                .map(|(l, r)| (l - r).powi(2))
                .sum::<f32>();
            assert!(
                error < signal * 0.001,
                "turn {turn} row {i} relative squared error {}",
                error / signal
            );
            let keep = (i + turn) % 4 + 1;
            single.commit_prefix(&g, pos, keep)?;
            batch[j].commit_prefix(&g, pos, keep)?;
            assert_eq!(batch[j].pos, single.pos);
        }
    }
    g.wait()
}
