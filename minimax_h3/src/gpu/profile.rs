//! Test-only wall times for one H3 block. Fence the serial Metal queue at
//! each outer boundary. Keep the CPU and GPU halves of split GEMMs concurrent.
use std::{
    cell::RefCell,
    collections::BTreeMap,
    time::{Duration, Instant},
};

#[derive(Default)]
struct Trace {
    active: bool,
    times: BTreeMap<String, Vec<Duration>>,
}

thread_local! {
    static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
}

pub(crate) struct Section<'a> {
    name: &'a str,
    start: Instant,
}

pub(crate) fn section(name: &str) -> Option<Section<'_>> {
    TRACE.with_borrow_mut(|trace| {
        let trace = trace.as_mut()?;
        if trace.active {
            return None;
        }
        trace.active = true;
        Some(Section {
            name,
            start: Instant::now(),
        })
    })
}

impl Drop for Section<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            return;
        }
        super::wait();
        let elapsed = self.start.elapsed();
        TRACE.with_borrow_mut(|trace| {
            let trace = trace.as_mut().unwrap();
            trace.active = false;
            trace
                .times
                .entry(self.name.to_owned())
                .or_default()
                .push(elapsed);
        });
    }
}

pub(crate) fn run(f: impl FnOnce() -> super::Tensor) -> super::Tensor {
    super::wait();
    assert!(TRACE.replace(Some(Trace::default())).is_none());
    let start = Instant::now();
    let result = f();
    super::wait();
    let total = start.elapsed();
    let trace = TRACE.take().unwrap();
    assert!(!trace.active);
    let mut measured = Duration::ZERO;
    eprintln!(
        "Synchronized block 0: {:.6}s, split projections: {}",
        total.as_secs_f64(),
        super::split_projections()
    );
    for (name, times) in trace.times {
        let time: Duration = times.iter().sum();
        measured += time;
        eprintln!(
            "{name}: {:.6}s ({:.2}%), {} calls, min {:.3} ms, max {:.3} ms",
            time.as_secs_f64(),
            100. * time.div_duration_f64(total),
            times.len(),
            times.iter().min().unwrap().as_secs_f64() * 1000.,
            times.iter().max().unwrap().as_secs_f64() * 1000.
        );
    }
    eprintln!(
        "Other host work and instrumentation: {:.6}s",
        (total - measured).as_secs_f64()
    );
    result
}
