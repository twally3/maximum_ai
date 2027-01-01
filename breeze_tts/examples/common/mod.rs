//! Shared setup for the standalone examples. Each binary uses a subset of these helpers.
#![allow(dead_code)]

use breeze_tts::{Audio, Breeze, DialogueScript, Generation, Options, Reference, Request, Result};
use std::path::{Path, PathBuf};

pub fn setup(name: &str) -> Result<(Breeze, PathBuf)> {
    let mut options = Options::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--local-files-only" => options.local_files_only = true,
            "--backend" => {
                options.backend = args.next().ok_or("missing --backend value")?.parse()?
            }
            "-h" | "--help" => {
                println!(
                    "cargo run --release -p breeze_tts --example {name} -- [--local-files-only] [--backend auto|cpu|metal]"
                );
                std::process::exit(0);
            }
            _ => return Err(format!("unexpected argument {arg}, use --help for usage").into()),
        }
    }
    let model = Breeze::load(&options)?;
    let base = Path::new("outputs/breeze-examples");
    std::fs::create_dir_all(base)?;
    let mut dir = base.join(name);
    for n in 2.. {
        match std::fs::create_dir(&dir) {
            Ok(()) => break,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                dir = base.join(format!("{name}-{n}"));
            }
            Err(e) => return Err(e.into()),
        }
    }
    println!("Using {:?}, writing to {}", model.backend(), dir.display());
    Ok((model, dir))
}

pub const DEEP: &str = "A British man with a deep, resonant, elderly voice.";
pub const HIGH: &str = "An American woman with a bright, high, energetic voice.";
pub const NARRATION: &str = "I have spent three hundred years studying the ancient arts of magic.";

/// Make a synthetic stand-in for a recording supplied by the caller.
pub fn design(model: &Breeze, text: &str, instruction: &str) -> Result<Audio> {
    let request = Request::new(text).with_instruction(instruction);
    model.synthesize(
        &request,
        &Generation {
            cfg_scale: 4.,
            ..Default::default()
        },
    )
}

pub fn narrator(model: &Breeze, dir: &Path) -> Result<Reference> {
    let audio = design(model, NARRATION, DEEP)?;
    audio.write_wav(dir.join("narrator.wav"))?;
    model.reference(&audio, NARRATION)
}

/// Point the bundled script at synthetic recordings in this run's directory.
/// A script with existing recordings can go straight to script.prepare(model).
pub fn make_voices(model: &Breeze, dir: &Path, script: &mut DialogueScript) -> Result<()> {
    for (id, instruction) in [("S0", DEEP), ("S1", HIGH)] {
        let voice = script
            .speakers
            .get_mut(id)
            .ok_or("missing example speaker")?;
        voice.audio = dir.join(format!("{id}.wav"));
        design(model, &voice.transcript, instruction)?.write_wav(&voice.audio)?;
    }
    Ok(())
}
