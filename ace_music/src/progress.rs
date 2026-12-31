//! Optional status messages for a single inference session. Keep them
//! independent of checkpoint callbacks and the lifetime of the GPU buffers.
use std::{
    fmt,
    time::{Duration, Instant},
};

type Handler = Box<dyn Fn(&str)>;

#[derive(Default)]
pub(crate) struct Progress(pub Option<Handler>);

impl Progress {
    pub fn log(&self, message: fmt::Arguments<'_>) {
        if let Some(report) = &self.0 {
            report(&message.to_string());
        }
    }

    pub fn group(&self, first: usize, count: usize, total: usize) {
        if total > 1 && count == 1 {
            self.log(format_args!("Composing song {} of {total}", first + 1));
        } else if total > 1 {
            self.log(format_args!(
                "Composing songs {}–{} of {total}",
                first + 1,
                first + count
            ));
        }
    }

    pub fn tokens(&self, stage: &'static str) -> Option<Tokens<'_>> {
        let report = self.0.as_deref()?;
        let start = Instant::now();
        Some(Tokens {
            report,
            stage,
            start,
            last: start,
            count: 0,
        })
    }
}

pub(crate) struct Tokens<'a> {
    report: &'a dyn Fn(&str),
    stage: &'static str,
    start: Instant,
    last: Instant,
    pub count: usize,
}

impl Tokens<'_> {
    // A speculative round can cross a reporting boundary by several tokens.
    // Report by elapsed time so slow and fast checkpoints get similar feedback.
    pub fn update(&mut self, music: Option<(usize, usize)>, done: bool) {
        let now = Instant::now();
        if !done && now.duration_since(self.last) < Duration::from_secs(1) {
            return;
        }
        self.last = now;
        let rate = self.count as f64 / now.duration_since(self.start).as_secs_f64().max(1e-6);
        let state = if done { " complete" } else { "" };
        let stage = self.stage;
        let count = self.count;
        let message = match music {
            Some((prefix, budget)) => {
                let total = prefix + count;
                format!(
                    "{stage}{state} • {total}/{budget} tokens • {:.2} s of audio • {rate:.1} tokens/s",
                    total as f64 / 25.
                )
            }
            None => format!("{stage}{state} • {count} tokens • {rate:.1} tokens/s"),
        };
        (self.report)(&message);
    }

    // Streaming may spend seconds rendering audio inside the LM callback.
    pub fn exclude(&mut self, elapsed: Duration) {
        self.start += elapsed;
    }
}
