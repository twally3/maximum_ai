//! Run inside the crate's test binary so the benchmark needs no extra dependencies.
use super::*;
use std::{env, fs, path::Path, time::Instant};

fn requests(row: &str, trial: u64) -> Result<(&str, Vec<Request>)> {
    let fields = row.split_whitespace().collect::<Vec<_>>();
    let &[tag, width, seconds, mode, method, steps, scale, abc, no_end] = fields.as_slice() else {
        return Err(invalid("Invalid benchmark row"));
    };
    if !matches!(mode, "fixed" | "stream" | "whole")
        || !matches!(abc, "0" | "1")
        || !matches!(no_end, "0" | "1")
    {
        return Err(invalid("Invalid benchmark controls"));
    }
    let render = Render {
        sampler: match method {
            "euler" => Sampler::Euler,
            "ab3" => Sampler::Ab3,
            "midpoint" => Sampler::Midpoint,
            _ => return Err(invalid("Invalid sampler")),
        },
        steps: steps.parse()?,
        cfg_scale: scale.parse()?,
        fixed_window: mode == "fixed",
        whole_song: mode == "whole",
        ..Default::default()
    };
    let captions = [
        "Sparse brushed drums and soft piano",
        "Quiet downtempo synth pop, clear female voice, soft electric piano",
        "Cello and violin in a slow waltz, chamber music",
        "Fast syncopated drum and bass with distorted synths",
    ];
    let duration = Some(seconds.parse()?);
    let words = "[Verse]\nWe drew the sky on a scrap of paper\nFolded the stars and sent them away";
    let jobs = (0..width.parse::<usize>()?)
        .map(|i| {
            let vocal = i % 4 == 1;
            Request {
                caption: captions[i % 4].into(),
                lyrics: if vocal { words.into() } else { String::new() },
                language: vocal.then(|| "en".into()),
                duration,
                abc: abc == "1",
                no_end: no_end == "1",
                seed: 42 + 1009 * trial + i as u64,
                render: render.clone(),
                ..Default::default()
            }
        })
        .collect();
    Ok((tag, jobs))
}

const CASES: &str = include_str!("end-to-end.tsv");

#[test]
fn benchmark_requests() -> Result<()> {
    for line in CASES.lines().filter(|line| !line.starts_with('#')) {
        let (_, jobs) = requests(line, 0)?;
        assert!(!jobs.is_empty());
        for r in jobs {
            r.validate()?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires cached ACE models and Metal"]
fn end_to_end_matrix() -> Result<()> {
    // Model::new validates the precision. The target and DSpark use the
    // same bit width. Audio precision is independent of the language model.
    let bits = match env::var("ACE_BITS") {
        Ok(value) => value.parse()?,
        // Keep the published Q4 benchmark reproducible across generation defaults.
        Err(env::VarError::NotPresent) => 4,
        Err(error) => return Err(error.into()),
    };
    let mut model = Model::new(Config {
        bits,
        draft_text: 7,
        draft_music: 4,
        local_files_only: true,
        ..Default::default()
    })?;
    model.preload()?;
    println!("ACE_BITS={bits}");
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../outputs")
        .join(format!("ace-bench-{}", std::process::id()));
    fs::create_dir_all(dir.parent().unwrap())?;
    fs::create_dir(&dir)?;
    let mut run = |row: &str, k: u64| -> Result<()> {
        let (tag, jobs) = requests(row, k)?;
        let start = Instant::now();
        let compositions = model.compose_batch(&jobs, 4)?;
        let mid = Instant::now();
        let songs = jobs
            .iter()
            .zip(compositions)
            .map(|(r, c)| model.render_composition(r, c))
            .collect::<Result<Vec<_>>>()?;
        let render = Instant::now();
        for (i, song) in songs.iter().enumerate() {
            save_audio_with_gain(dir.join(format!("{i}.wav")), &song.audio, true)?;
        }
        let end = Instant::now();
        assert_eq!(jobs.len(), songs.len());
        let mut lengths = Vec::new();
        for (i, song) in songs.iter().enumerate() {
            let frames = song.composition.tokens.len();
            assert!(frames > 0 && frames <= jobs[i].budget());
            if jobs[i].no_end {
                assert_eq!(frames, jobs[i].budget());
            }
            assert_eq!(song.audio.rows, frames * 1920);
            assert_eq!(song.latent.len(), frames * 128);
            assert!(song.audio.finite() && song.audio.data.iter().any(|&x| x != 0.));
            let path = dir.join(format!("{i}.wav"));
            assert_eq!(
                fs::metadata(&path)?.len(),
                (44 + song.audio.rows * 6) as u64
            );
            fs::remove_file(path)?;
            lengths.push(frames.to_string());
        }
        println!(
            "TIME {tag} {k} {} {:.6} {:.6} {:.6} {:.6}",
            lengths.join(","),
            (end - start).as_secs_f64(),
            (mid - start).as_secs_f64(),
            (render - mid).as_secs_f64(),
            (end - render).as_secs_f64()
        );
        Ok(())
    };
    let filter = env::var("ACE_CASES").unwrap_or_default();
    let first = env::var("ACE_FIRST")
        .unwrap_or_else(|_| "0".into())
        .parse()?;
    let runs = env::var("ACE_RUNS")
        .unwrap_or_else(|_| "3".into())
        .parse()?;
    run("warm 1 1 whole euler 2 1 0 0", 0)?;
    let mut measured = 0;
    for k in first..runs {
        for line in CASES.lines().filter(|line| !line.starts_with('#')) {
            if filter.is_empty()
                || filter
                    .split(',')
                    .any(|tag| Some(tag) == line.split_whitespace().next())
            {
                run(line, k)?;
                measured += 1;
            }
        }
    }
    fs::remove_dir(dir)?;
    assert!(measured > 0, "No matching benchmark trials");
    Ok(())
}
