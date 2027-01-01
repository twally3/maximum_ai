//! Transfer a different speaker's performance to a new sentence in three ways.
mod common;
use breeze_tts::{Generation, Performance, Request, Result};

fn main() -> Result<()> {
    let (model, dir) = common::setup("performance_transfer")?;
    let narrator = common::narrator(&model, &dir)?;

    // Record two demonstrations in the same synthetic voice.
    let text = "I left my favorite yellow umbrella by the front door this morning.";
    let speaker = common::design(&model, text, common::HIGH)?;
    speaker.write_wav(dir.join("demonstrator.wav"))?;
    let mut demo = Request::new("The ice cream truck is outside.")
        .with_reference(model.reference(&speaker, text)?);
    demo.speaker = "S1".into();
    let perform = |instruction: &str| {
        model.synthesize(
            &demo.clone().with_instruction(instruction),
            &Generation {
                cfg_scale: 4.,
                ..Default::default()
            },
        )
    };
    let mut calm =
        perform("Speak in a calm, matter-of-fact tone, as if reading a routine notice.")?;
    let mut excited = perform(
        "You are bursting with excitement! Shout with pure joy and delight, your pitch jumping up with excitement.",
    )?;

    // Contrast needs equal encoded lengths. Both transcripts are identical,
    // so pad only the shorter synthetic take with trailing silence.
    let length = calm.samples.len().max(excited.samples.len());
    calm.samples.resize(length, 0.);
    excited.samples.resize(length, 0.);
    calm.write_wav(dir.join("calm.wav"))?;
    excited.write_wav(dir.join("excited.wav"))?;
    let excited = model.reference(&excited, &demo.text)?;
    let calm = model.reference(&calm, &demo.text)?;

    let line = Request::new("The parcel is on the doorstep.").with_reference(narrator);
    let guided = line
        .clone()
        .with_performance(Performance::new(excited.clone()));
    let mut settings = Generation {
        seed: 7,
        ..Default::default()
    };
    model
        .synthesize(&guided, &settings)?
        .write_wav(dir.join("audio-only.wav"))?;

    let directed = guided.with_instruction(
        "Match the previous speaker's emotion, energy and intonation closely, while keeping your own voice.",
    );
    settings.cfg_scale = 2.5;
    model
        .synthesize(&directed, &settings)?
        .write_wav(dir.join("directed.wav"))?;

    // Swap the two demonstrations to hear the effect of audio guidance alone.
    settings.cfg_scale = 2.;
    for (file, positive, negative) in [
        ("contrast.wav", excited.clone(), calm.clone()),
        ("reversed.wav", calm, excited),
    ] {
        let performance = Performance::new(positive).with_negative(negative);
        let contrast = line.clone().with_performance(performance);
        model
            .synthesize(&contrast, &settings)?
            .write_wav(dir.join(file))?;
    }
    Ok(())
}
