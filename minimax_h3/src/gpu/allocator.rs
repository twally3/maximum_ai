//! Test-only trace of the isolated block. Record ownership changes on the
//! submitting thread without adding Metal waits inside the block.
use std::{cell::RefCell, collections::HashMap, time::Instant};

#[derive(Clone, Copy)]
enum Event {
    Phase(&'static str),
    Request {
        id: usize,
        bytes: usize,
        capacity: usize,
        reused: bool,
    },
    Return(usize),
    Upload(usize),
}

thread_local! {
    static EVENTS: RefCell<Option<Vec<Event>>> = const { RefCell::new(None) };
}

fn record(event: Event) {
    EVENTS.with_borrow_mut(|events| {
        if let Some(events) = events {
            events.push(event);
        }
    });
}

pub(crate) fn phase(name: &'static str) {
    record(Event::Phase(name));
}

pub(super) fn request(id: super::Id, bytes: usize, capacity: usize, temporary: bool, reused: bool) {
    record(if temporary {
        Event::Request {
            id: id as usize,
            bytes,
            capacity,
            reused,
        }
    } else {
        Event::Upload(bytes)
    });
}

// Only the last Rc releases a temporary. Views do not own separate buffers.
pub(super) fn recycle(id: super::Id) {
    record(Event::Return(id as usize));
}

#[derive(Default)]
struct Phase {
    name: &'static str,
    new: usize,
    hits: usize,
    fresh: usize,
    peak: usize,
    capacity: usize,
    idle_at_end: usize,
}

#[derive(Default)]
struct Report {
    phases: Vec<Phase>,
    live: usize,
    held: usize,
    capacity: usize,
    peak: usize,
    idle_at_peak: usize,
    best_fit: usize,
    uploads: usize,
}

impl Report {
    fn replay(events: &[Event]) -> Self {
        let mut report = Self::default();
        // Track the capacity loaned to each actual allocation in a simulated
        // best-fit pool. Return that capacity even for a smaller request.
        let mut active = HashMap::new();
        let mut free = Vec::new();
        for &event in events {
            if let Event::Phase(name) = event {
                report.phases.push(Phase {
                    name,
                    peak: report.live,
                    capacity: report.capacity,
                    idle_at_end: report.capacity - report.held,
                    ..Phase::default()
                });
                continue;
            }
            let phase = report.phases.last_mut().expect("missing block phase");
            match event {
                Event::Request {
                    id,
                    bytes,
                    capacity,
                    reused,
                } => {
                    assert!(capacity >= bytes);
                    if reused {
                        phase.hits += 1;
                    } else {
                        assert_eq!(capacity, bytes);
                        report.capacity += capacity;
                        phase.new += 1;
                        phase.fresh += bytes;
                    }
                    let fit = free
                        .iter()
                        .enumerate()
                        .filter(|&(_, &n)| n >= bytes)
                        .min_by_key(|&(_, &n)| n)
                        .map(|(i, _)| i);
                    let size = if let Some(i) = fit {
                        free.swap_remove(i)
                    } else {
                        report.best_fit += bytes;
                        bytes
                    };
                    assert!(active.insert(id, (bytes, capacity, size)).is_none());
                    report.live += bytes;
                    report.held += capacity;
                    if report.live > report.peak {
                        report.peak = report.live;
                        report.idle_at_peak = report.capacity - report.held;
                    }
                }
                Event::Return(id) => {
                    let (bytes, capacity, size) = active.remove(&id).expect("unknown temporary");
                    report.live -= bytes;
                    report.held -= capacity;
                    free.push(size);
                }
                Event::Upload(bytes) => report.uploads += bytes,
                Event::Phase(_) => unreachable!(),
            }
            phase.peak = phase.peak.max(report.live);
            phase.capacity = report.capacity;
            phase.idle_at_end = report.capacity - report.held;
        }
        report
    }
}

fn gib(bytes: usize) -> f64 {
    bytes as f64 / (1 << 30) as f64
}

pub(crate) fn run(f: impl FnOnce() -> super::Tensor) -> super::Tensor {
    super::wait();
    assert_eq!(super::recycled_bytes(), 0, "start with an empty pool");
    let before = unsafe { super::h3_gpu_bytes() };
    assert!(EVENTS.replace(Some(Vec::with_capacity(2048))).is_none());
    let start = Instant::now();
    let result = f();
    super::wait();
    let elapsed = start.elapsed();
    let events = EVENTS.take().unwrap();
    let r = Report::replay(&events);
    let idle = super::recycled_bytes();
    assert_eq!(r.capacity - r.held, idle);
    assert_eq!(r.live, result.n * result.d * 2);
    assert_eq!(r.held, result.data.buffer.as_ref().unwrap().1 * 2);
    if !super::EXACT_SIZE.get() {
        assert_eq!(r.capacity, r.best_fit);
    }
    let after = unsafe { super::h3_gpu_bytes() };
    eprintln!(
        "Block 0 {:.3}s, split projections {}, Metal before {:.4} GiB, after {:.4} GiB",
        elapsed.as_secs_f64(),
        super::split_projections(),
        gib(before),
        gib(after)
    );
    eprintln!(
        "Temporary buffers requested inside block 0 (GiB), excluding pre-existing input and weight uploads"
    );
    eprintln!("Phase | new | reused | new GiB | peak live | capacity at end | pooled at end");
    for p in &r.phases {
        eprintln!(
            "{} | {} | {} | {:.4} | {:.4} | {:.4} | {:.4}",
            p.name,
            p.new,
            p.hits,
            gib(p.fresh),
            gib(p.peak),
            gib(p.capacity),
            gib(p.idle_at_end)
        );
    }
    eprintln!(
        "Peak live {:.4} GiB, pooled at first live peak {:.4} GiB, final live {:.4} GiB, final pooled {:.4} GiB",
        gib(r.peak),
        gib(r.idle_at_peak),
        gib(r.live),
        gib(idle)
    );
    eprintln!(
        "Actual capacity {:.4} GiB, simulated best-fit {:.4} GiB, separate upload bytes {:.4} GiB",
        gib(r.capacity),
        gib(r.best_fit),
        gib(r.uploads)
    );
    result
}

#[test]
fn trace_replays_reuse_and_preserves_loaned_capacity() {
    use Event::*;
    let r = Report::replay(&[
        Phase("a"),
        Upload(10),
        Request {
            id: 1,
            bytes: 8,
            capacity: 8,
            reused: false,
        },
        Request {
            id: 2,
            bytes: 4,
            capacity: 4,
            reused: false,
        },
        Return(1),
        Return(2),
        Phase("b"),
        Request {
            id: 3,
            bytes: 3,
            capacity: 3,
            reused: false,
        },
        Request {
            id: 1,
            bytes: 8,
            capacity: 8,
            reused: true,
        },
        Return(3),
        Request {
            id: 2,
            bytes: 4,
            capacity: 4,
            reused: true,
        },
    ]);
    assert_eq!(
        (r.capacity, r.best_fit, r.peak, r.live, r.uploads),
        (15, 12, 12, 12, 10)
    );
    assert_eq!((r.phases[1].hits, r.phases[1].idle_at_end), (2, 3));
}

#[test]
fn capacity_in_use_is_distinct_from_logical_size() {
    let report = Report::replay(&[
        Event::Phase("a"),
        Event::Request {
            id: 1,
            bytes: 8,
            capacity: 8,
            reused: false,
        },
        Event::Return(1),
        Event::Request {
            id: 1,
            bytes: 3,
            capacity: 8,
            reused: true,
        },
    ]);
    assert_eq!(
        (report.live, report.held, report.phases[0].idle_at_end),
        (3, 8, 0)
    );
}
