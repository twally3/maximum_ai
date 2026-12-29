//! Isolated probes for at most one diffusion pass or video VAE decoding alone.
mod apps;

use super::{
    Layout, Mod, PROJECTION_TILE_ROWS, Target, Tensor, Weights, block, project_input,
    project_output, schedule, times,
};
use crate::{Pool, Preset, adapter::Sampling, gpu, math::Linear, model};
use std::{
    cell::Cell,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

const GIB: u64 = 1 << 30;
const VAE_TIMEOUT: u64 = 15 * 60;
const RESERVE: u64 = 4 * GIB;
// Previous 104008-row peak minus setup, the packed first block and
// the already allocated input: 19.821 - 3.917 - 0.405 - 1.042 GiB.
// Round the remaining workspace up to the next GiB.
const FULL_WORKSPACE: u64 = 15 * GIB;
const STAGES: [(usize, usize); 4] = [(124, 42), (209, 2344), (294, 42), (345, 42)];
const CALIBRATION: [(usize, usize); 6] = [
    (22, 42),
    (56, 42),
    STAGES[0],
    STAGES[1],
    STAGES[2],
    STAGES[3],
];
// Same Ref2VA layout as the 131072-token dry run. Each reference has
// one latent frame and a matching span in the visual conditioning.
const IMAGE_GRID: [usize; 2] = [32, 43];
const IMAGE_TOKENS: usize = IMAGE_GRID[0] * IMAGE_GRID[1];
const IMAGE_COUNT: usize = 9;
const MAX_CONDITIONING_FIXTURE: usize = 14_722;

fn synthetic_references(tags: &mut [usize]) -> Vec<super::Condition> {
    let mut noise = crate::math::Noise(0);
    (0..IMAGE_COUNT)
        .map(|i| {
            // Five label tokens followed by the vision span and its delimiters.
            let start = i * (IMAGE_TOKENS + 7) + 5;
            tags[start..start + IMAGE_TOKENS + 2].fill(0);
            super::Condition {
                kind: crate::Kind::Image,
                grid: IMAGE_GRID,
                video: (0..IMAGE_TOKENS * 96).map(|_| noise.normal()).collect(),
                audio: Vec::new(),
            }
        })
        .collect()
}

#[derive(Default, Clone, Copy)]
#[repr(C)]
struct Stats {
    disk: u64,
    available: u64,
    swap: u64,
    pressure: u64,
    footprint: u64,
    peak: u64,
    resident: u64,
    compressed: u64,
    swapins: u64,
    swapouts: u64,
    compressor: u64,
    wired: u64,
    anonymous: u64,
    system_swapins: u64,
}

unsafe extern "C" {
    fn h3_memory_stats(stats: *mut Stats) -> bool;
    fn h3_gpu_bytes() -> usize;
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / GIB as f64
}

impl Stats {
    fn read() -> Self {
        let mut stats = Self::default();
        if !unsafe { h3_memory_stats(&mut stats) } {
            stop("cannot read macOS counters");
        }
        stats
    }

    fn report(self, label: &str) {
        eprintln!(
            "{label}: disk {:.2} GiB, free + file-backed {:.2} GiB, pressure {}, swap {:.3} GiB, footprint {:.3} GiB, process peak {:.3} GiB",
            gib(self.disk),
            gib(self.available),
            self.pressure,
            gib(self.swap),
            gib(self.footprint),
            gib(self.peak)
        );
        eprintln!(
            "Task swap-ins {:.2} MiB, RSS {:.3} GiB, task compressed {:.3} GiB, system compressor {:.3} GiB, wired {:.3} GiB, anonymous {:.3} GiB",
            gib(self.swapins) * 1024.,
            gib(self.resident),
            gib(self.compressed),
            gib(self.compressor),
            gib(self.wired),
            gib(self.anonymous)
        );
    }
}

// A synchronous Metal command may be in flight. End this dedicated test
// process rather than waiting for the command or running the next stage.
fn stop(reason: &str) -> ! {
    eprintln!("H3 memory probe stopped: {reason}");
    std::process::exit(2)
}

#[derive(Clone, Copy, PartialEq)]
enum Policy {
    Standard,
    Live,
    Experimental,
    Apps,
    LogPressure,
    Sustained,
}

impl Policy {
    fn monitors_apps(self) -> bool {
        self == Self::Apps || self.logs_critical()
    }

    fn logs_critical(self) -> bool {
        matches!(self, Self::LogPressure | Self::Sustained)
    }

    fn permits_warning(self) -> bool {
        self == Self::Experimental || self.monitors_apps()
    }
}

#[derive(Clone, Copy)]
struct Guard {
    policy: Policy,
    initial: Stats,
}

impl Guard {
    fn check(self, s: Stats, additional: u64) -> Result<(), &'static str> {
        let experimental = self.policy.permits_warning();
        let reserve = if experimental { 2 * GIB } else { RESERVE };
        let swap_limit = match self.policy {
            Policy::Apps | Policy::LogPressure | Policy::Sustained => 8 * GIB,
            Policy::Experimental => 2 * GIB,
            _ => GIB / 4,
        };
        if s.disk < 50 * GIB {
            return Err("less than 50 GiB of free disk");
        }
        match s.pressure {
            1 => (),
            2 if experimental => (),
            4 if self.policy.logs_critical() => (),
            4 => return Err("critical macOS memory pressure"),
            _ => return Err("macOS memory pressure is not normal"),
        }
        if self.policy != Policy::Standard {
            // The isolated child starts with a fresh task ledger.
            if self.policy == Policy::Sustained {
                if s.swapins >= GIB {
                    return Err("the probe read at least 1 GiB back from swap");
                }
            } else if s.swapins >= GIB / 16 {
                return Err("the probe read at least 64 MiB back from swap");
            }
            if !self.policy.monitors_apps()
                && s.swapouts.saturating_sub(self.initial.swapouts) >= swap_limit
            {
                return Err(if experimental {
                    "system swap-outs reached 2 GiB"
                } else {
                    "system swap-outs reached 256 MiB"
                });
            }
        }
        if s.swap.saturating_sub(self.initial.swap) >= swap_limit {
            return Err(match self.policy {
                Policy::Apps | Policy::LogPressure | Policy::Sustained => "swap grew by 8 GiB",
                Policy::Experimental => "swap grew by 2 GiB",
                _ => "swap grew by 256 MiB",
            });
        }
        if s.available < reserve + additional {
            return Err(if experimental {
                "insufficient memory for the 2 GiB reserve"
            } else {
                "insufficient memory for the 4 GiB reserve"
            });
        }
        Ok(())
    }

    fn sample(self, additional: u64) -> Stats {
        let s = Stats::read();
        if let Err(reason) = self.check(s, additional) {
            s.report("stop");
            stop(reason);
        }
        s
    }
}

// Keep a separate clock so pressure changes and progress reports cannot
// shorten a rate interval or clear a streak. Only count the H3 task ledger.
#[derive(Default)]
struct SwapRate {
    last: Duration,
    bytes: u64,
    streak: u32,
}

impl SwapRate {
    const MIB_PER_SEC: u32 = 16;
    const INTERVALS: u32 = 5;

    fn observe(&mut self, now: Duration, bytes: u64) -> Result<(), &'static str> {
        let dt = now - self.last;
        if dt < Duration::from_secs(1) {
            return Ok(());
        }
        let delta = bytes
            .checked_sub(self.bytes)
            .ok_or("H3 swap-in counter decreased")?;
        let rate = delta as f64 / (1 << 20) as f64 / dt.as_secs_f64();
        self.last = now;
        self.bytes = bytes;
        if rate < f64::from(Self::MIB_PER_SEC) {
            self.streak = 0;
        } else {
            self.streak += 1;
            eprintln!(
                "H3 swap-in rate {rate:.2} MiB/s at {:.3}s, consecutive high intervals {}/{}",
                now.as_secs_f64(),
                self.streak,
                Self::INTERVALS
            );
            if self.streak >= Self::INTERVALS {
                return Err("sustained H3 swap-in rate limit reached");
            }
        }
        Ok(())
    }
}

// Time consecutive warning samples independently of the resource checks.
#[derive(Default)]
struct Warning {
    since: Option<Duration>,
}

impl Warning {
    fn observe(
        &mut self,
        policy: Policy,
        pressure: u64,
        now: Duration,
    ) -> Result<(), &'static str> {
        if pressure == 2 {
            // The app monitors log pressure without a warning timeout.
            let since = *self.since.get_or_insert(now);
            if policy == Policy::Experimental && now - since >= Duration::from_secs(15) {
                return Err("macOS memory warning persisted for 15 seconds");
            }
        } else {
            self.since = None;
        }
        Ok(())
    }
}

fn guarded(swap: u64, additional: u64) -> Stats {
    Guard {
        policy: Policy::Standard,
        initial: Stats {
            swap,
            ..Stats::default()
        },
    }
    .sample(additional)
}

#[test]
fn resource_limits() {
    let ok = Stats {
        disk: 50 * GIB,
        available: 10 * GIB,
        pressure: 1,
        ..Stats::default()
    };
    let guard = Guard {
        policy: Policy::Standard,
        initial: ok,
    };
    assert!(guard.check(ok, 6 * GIB).is_ok());
    assert!(guard.check(ok, 6 * GIB + 1).is_err());
    for bad in [
        Stats {
            disk: 50 * GIB - 1,
            ..ok
        },
        Stats { pressure: 2, ..ok },
        Stats { pressure: 4, ..ok },
        Stats {
            swap: GIB / 4,
            ..ok
        },
    ] {
        assert!(guard.check(bad, 0).is_err());
    }
}

#[test]
fn live_paging_limits() {
    let initial = Stats {
        swapouts: 10 * GIB,
        disk: 50 * GIB,
        available: RESERVE,
        pressure: 1,
        ..Stats::default()
    };
    let guard = Guard {
        policy: Policy::Live,
        initial,
    };
    let mut now = Stats {
        swapins: GIB / 16 - 1,
        swapouts: initial.swapouts + GIB / 4 - 1,
        ..initial
    };
    assert!(guard.check(now, 0).is_ok());
    now.swapins += 1;
    assert!(guard.check(now, 0).is_err());
    now.swapins = 0;
    now.swapouts += 1;
    assert!(guard.check(now, 0).is_err());
}

#[test]
fn experimental_warning_must_be_consecutive() {
    let mut warning = Warning::default();
    let mut sample =
        |pressure, ms| warning.observe(Policy::Experimental, pressure, Duration::from_millis(ms));
    assert!(sample(2, 0).is_ok());
    assert!(sample(2, 14_999).is_ok());
    assert!(sample(1, 15_000).is_ok());
    assert!(sample(2, 16_000).is_ok());
    assert!(sample(2, 30_999).is_ok());
    assert!(sample(2, 31_000).is_err());
}

#[test]
fn app_monitoring_logs_sustained_warning_without_stopping() {
    let mut warning = Warning::default();
    for seconds in [0, 15, 60, 299] {
        warning
            .observe(Policy::Apps, 2, Duration::from_secs(seconds))
            .unwrap();
        assert_eq!(warning.since, Some(Duration::ZERO));
    }
    warning
        .observe(Policy::Apps, 1, Duration::from_secs(299))
        .unwrap();
    assert_eq!(warning.since, None);
}

#[test]
fn experimental_limits_apply_even_during_warning() {
    let initial = Stats {
        disk: 50 * GIB,
        available: 10 * GIB,
        pressure: 1,
        swap: GIB,
        swapouts: 10 * GIB,
        ..Stats::default()
    };
    let guard = Guard {
        policy: Policy::Experimental,
        initial,
    };
    let ok = Stats {
        pressure: 2,
        available: 2 * GIB,
        swap: initial.swap + 2 * GIB - 1,
        swapouts: initial.swapouts + 2 * GIB - 1,
        swapins: GIB / 16 - 1,
        ..initial
    };
    assert!(guard.check(ok, 0).is_ok());
    for s in [
        Stats { pressure: 4, ..ok },
        Stats { pressure: 0, ..ok },
        Stats {
            disk: ok.disk - 1,
            ..ok
        },
        Stats {
            available: ok.available - 1,
            ..ok
        },
        Stats {
            swap: ok.swap + 1,
            ..ok
        },
        Stats {
            swapouts: ok.swapouts + 1,
            ..ok
        },
        Stats {
            swapins: ok.swapins + 1,
            ..ok
        },
    ] {
        assert!(guard.check(s, 0).is_err());
    }
    let live = Guard {
        policy: Policy::Live,
        initial,
    };
    assert!(
        live.check(
            Stats {
                pressure: 2,
                ..initial
            },
            0
        )
        .is_err()
    );
    assert!(
        live.check(
            Stats {
                swap: initial.swap + GIB / 4,
                ..initial
            },
            0
        )
        .is_err()
    );
    assert!(
        live.check(
            Stats {
                available: RESERVE - 1,
                ..initial
            },
            0
        )
        .is_err()
    );
}

#[test]
fn app_monitoring_limits_net_swap_and_task_reads() {
    let initial = Stats {
        disk: 50 * GIB,
        available: 2 * GIB,
        pressure: 1,
        swap: GIB,
        ..Stats::default()
    };
    let guard = Guard {
        policy: Policy::Apps,
        initial,
    };
    let ok = Stats {
        pressure: 2,
        swap: initial.swap + 8 * GIB - 1,
        swapouts: 12 * GIB,
        swapins: GIB / 16 - 1,
        ..initial
    };
    assert!(guard.check(ok, 0).is_ok());
    for bad in [
        Stats {
            swap: ok.swap + 1,
            ..ok
        },
        Stats {
            swapins: ok.swapins + 1,
            ..ok
        },
        Stats { pressure: 4, ..ok },
        Stats { pressure: 0, ..ok },
        Stats {
            disk: ok.disk - 1,
            ..ok
        },
        Stats {
            available: ok.available - 1,
            ..ok
        },
    ] {
        assert!(guard.check(bad, 0).is_err());
    }
}

#[test]
fn critical_pressure_logging_keeps_all_resource_limits() {
    let (policy, trial) = configuration("log-pressure-pass");
    assert!(policy.monitors_apps() && trial == Some(Trial::Pass));
    let guard = Guard {
        policy,
        initial: Stats::default(),
    };
    let ok = Stats {
        pressure: 4,
        disk: 50 * GIB,
        available: 2 * GIB,
        swap: 8 * GIB - 1,
        swapins: GIB / 16 - 1,
        swapouts: 12 * GIB,
        ..Stats::default()
    };
    let mut warning = Warning::default();
    for (seconds, pressure) in [(0, 2), (100, 2), (101, 4), (2399, 4)] {
        guard.check(Stats { pressure, ..ok }, 0).unwrap();
        warning
            .observe(policy, pressure, Duration::from_secs(seconds))
            .unwrap();
    }
    for bad in [
        Stats { pressure: 0, ..ok },
        Stats {
            swap: ok.swap + 1,
            ..ok
        },
        Stats {
            swapins: ok.swapins + 1,
            ..ok
        },
        Stats {
            disk: ok.disk - 1,
            ..ok
        },
        Stats {
            available: ok.available - 1,
            ..ok
        },
    ] {
        assert!(guard.check(bad, 0).is_err());
    }
}

#[test]
fn sustained_swap_in_rate_uses_real_time_and_resets_after_a_quiet_interval() {
    let mut rate = SwapRate::default();
    let mut sample = |ms, mib| rate.observe(Duration::from_millis(ms), mib * (GIB / 1024));
    // Two separate bursts with the approximate sizes from the previous pass.
    sample(1000, 49_u64).unwrap();
    sample(2000, 49).unwrap();
    sample(34000, 64).unwrap();
    for i in 1..=4 {
        sample(34000 + i * 1000, 64 + i * 16).unwrap();
    }
    // The delayed sample has 16 MiB in two seconds, so it resets the streak.
    sample(40000, 144).unwrap();
    for i in 1..=4 {
        sample(40000 + i * 1000, 144 + i * 16).unwrap();
    }
    sample(44999, 224).unwrap();
    assert!(sample(45000, 224).is_err());
}

#[test]
fn sustained_pass_keeps_resource_limits_and_caps_total_task_reads() {
    let (policy, trial) = configuration("sustained-pass");
    assert!(policy == Policy::Sustained && policy.monitors_apps() && trial == Some(Trial::Pass));
    let guard = Guard {
        policy,
        initial: Stats::default(),
    };
    let ok = Stats {
        pressure: 4,
        disk: 50 * GIB,
        available: 2 * GIB,
        swap: 8 * GIB - 1,
        swapins: GIB - 1,
        swapouts: 12 * GIB,
        system_swapins: 2 * GIB,
        ..Stats::default()
    };
    guard.check(ok, 0).unwrap();
    for bad in [
        Stats { pressure: 0, ..ok },
        Stats {
            swap: ok.swap + 1,
            ..ok
        },
        Stats { swapins: GIB, ..ok },
        Stats {
            disk: ok.disk - 1,
            ..ok
        },
        Stats {
            available: ok.available - 1,
            ..ok
        },
    ] {
        assert!(guard.check(bad, 0).is_err());
    }
}

#[test]
fn full_residency_requires_workspace_and_reserve() {
    let mut stats = Stats {
        disk: 86 * GIB,
        pressure: 1,
        available: 19 * GIB,
        ..Stats::default()
    };
    let guard = Guard {
        policy: Policy::Standard,
        initial: stats,
    };
    assert!(guard.check(stats, FULL_WORKSPACE).is_ok());
    stats.available -= 1;
    assert!(guard.check(stats, 0).is_ok());
    assert!(guard.check(stats, FULL_WORKSPACE).is_err());
}

fn full_resolution(frames: usize) -> Target {
    Target {
        grid: [24, 42],
        frames,
        steps: 5,
        max_tokens: Target::MAX_TOKENS,
    }
}

fn layout(frames: usize, prompt: usize) -> Layout {
    let target = full_resolution(frames);
    Layout::new(&target, &vec![1; prompt], &[])
}

#[test]
fn calibration_packs_the_full_budget_into_one_guarded_block() {
    assert!(matches!(
        configuration("calibrate-max"),
        (Policy::Sustained, Some(Trial::Live(1)))
    ));
    let target = full_resolution(345);
    let mut tags = vec![1; MAX_CONDITIONING_FIXTURE];
    let conditions = synthetic_references(&mut tags);
    let layout = Layout::new(&target, &tags, &conditions);
    let references = layout.audio - tags.len();
    assert_eq!(references, 12_384);
    assert_eq!(layout.video - layout.audio, 1_150);
    assert_eq!(layout.rows.len() - layout.video, 102_816);
    assert_eq!(layout.rows.len(), 131_072);
    target.check_budget(references, tags.len()).unwrap();
    assert!(target.check_budget(references, tags.len() + 1).is_err());
}

#[test]
fn stage_sizes() {
    assert!(matches!(
        configuration("calibrate-prompt"),
        (Policy::Sustained, Some(Trial::Live(1)))
    ));
    assert_eq!(layout(345, 4096).rows.len(), 108062);
    assert!(matches!(
        configuration("calibrate"),
        (Policy::Sustained, Some(Trial::Live(1)))
    ));
    assert_eq!(
        CALIBRATION.map(|(f, p)| layout(f, p).rows.len()),
        [7172, 17364, 37752, 65536, 88718, 104008]
    );
    assert_eq!(
        STAGES.map(|(f, p)| layout(f, p).rows.len()),
        [37752, 65536, 88718, 104008]
    );
}

#[test]
#[ignore = "requires Metal and cached checkpoints for the selected probe"]
fn staged() -> native::Result<()> {
    // Keep this out of general --include-ignored runs.
    let mode = std::env::var("H3_MEMORY_PROBE").unwrap_or_default();
    if !matches!(
        mode.as_str(),
        "1" | "profile"
            | "allocator"
            | "compare"
            | "resident"
            | "live"
            | "experimental"
            | "apps"
            | "five"
            | "apps-pass"
            | "log-pressure-pass"
            | "sustained-pass"
            | "calibrate"
            | "calibrate-prompt"
            | "calibrate-max"
            | "vae"
            | "pass"
    ) {
        eprintln!(
            "Set H3_MEMORY_PROBE to 1, profile, allocator, compare, resident, live, experimental, apps, five, apps-pass, log-pressure-pass, sustained-pass, calibrate, calibrate-prompt, calibrate-max, vae or pass."
        );
        return Ok(());
    }
    if cfg!(debug_assertions) {
        return Err(native::invalid("use --release"));
    }
    // Each Metal context and process high-water mark must start fresh.
    let start = Instant::now();
    let initial = Stats::read();
    let compare = mode == "compare";
    let sizes: &[_] = match mode.as_str() {
        "calibrate" => &CALIBRATION,
        "calibrate-prompt" => &[(345, 4096)],
        "calibrate-max" => &[(345, MAX_CONDITIONING_FIXTURE)],
        _ => &STAGES,
    };
    let (policy, trial) = configuration(&mode);
    let vae_only = trial == Some(Trial::Vae);
    let live = policy != Policy::Standard;
    let experimental = policy.permits_warning();
    let mut guard = Guard { policy, initial };
    let Ok(index) = std::env::var("H3_PROBE_STAGE") else {
        let exe = std::env::current_exe()?;
        let first = if matches!(mode.as_str(), "1" | "calibrate") {
            0
        } else {
            sizes.len() - 1
        };
        // The parent owns the reference so a watchdog exit in either child
        // still cleans it up. Only one block's output is stored on disk.
        let scratch = compare.then(crate::test_dir::TestDir::new);
        let stages = (first..sizes.len()).chain(compare.then_some(first));
        for (run, i) in stages.enumerate() {
            let stats = guard.sample(4 * GIB);
            let mut command = std::process::Command::new(&exe);
            if let Some(dir) = &scratch {
                if stats.disk < 52 * GIB {
                    return Err(native::invalid(
                        "insufficient disk for BF16 reference and 50 GiB reserve",
                    ));
                }
                command
                    .env("H3_COMPARE_FILE", dir.0.join("block0.bf16"))
                    .env("H3_COMPARE_POOL", if run == 0 { "exact" } else { "best" });
            }
            command
                .args([
                    "--exact",
                    "dit::memory::staged",
                    "--ignored",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env("H3_PROBE_STAGE", i.to_string())
                .env("H3_PROBE_SWAP", initial.swap.to_string())
                .env("H3_PROBE_SWAPOUTS", initial.swapouts.to_string())
                .env("H3_PROBE_ELAPSED", start.elapsed().as_secs().to_string());
            let status = if policy.monitors_apps() {
                apps::run(&mut command)?
            } else {
                command.status()?
            };
            if live && (!status.success() || policy.monitors_apps()) {
                // App monitoring already waits for queued page-outs after exit.
                if !policy.monitors_apps() {
                    std::thread::sleep(Duration::from_secs(2));
                }
                let after = Stats::read();
                eprintln!(
                    "Two seconds after exit: pressure {}, swap {:.2} MiB, system swap-outs {:.2} MiB, free + file-backed {:.2} GiB, disk {:.2} GiB",
                    after.pressure,
                    gib(after.swap) * 1024.,
                    gib(after.swapouts.saturating_sub(initial.swapouts)) * 1024.,
                    gib(after.available),
                    gib(after.disk)
                );
            }
            if !status.success() {
                return Err(native::invalid(format!(
                    "stage {} stopped ({status})",
                    i + 1
                )));
            }
        }
        eprintln!("Total elapsed {:.2}s", start.elapsed().as_secs_f64());
        return Ok(());
    };
    let (frames, prompt) = sizes[index.parse::<usize>()?];
    let swap = std::env::var("H3_PROBE_SWAP")?
        .parse::<u64>()?
        .min(initial.swap);
    let elapsed = Duration::from_secs(std::env::var("H3_PROBE_ELAPSED")?.parse()?);
    guard.initial.swap = swap;
    guard.initial.swapouts = std::env::var("H3_PROBE_SWAPOUTS")?.parse()?;
    if policy.monitors_apps() {
        let critical = if policy.logs_critical() {
            "logged only"
        } else {
            "immediate stop"
        };
        let timeout = if vae_only {
            format!("{VAE_TIMEOUT} s total")
        } else if trial == Some(Trial::Pass) {
            "300 s through block 0 then 2400 s total".to_owned()
        } else {
            "300 s".to_owned()
        };
        let reads = if policy == Policy::Sustained {
            format!(
                "{} MiB/s for {} consecutive 1 s intervals or 1 GiB total",
                SwapRate::MIB_PER_SEC,
                SwapRate::INTERVALS
            )
        } else {
            "64 MiB".to_owned()
        };
        eprintln!(
            "App monitoring: warning logged only, critical {critical}, reserve 2 GiB, swap growth 8 GiB, system swap-outs logged only, H3 swap-ins {reads}, disk 50 GiB, timeout {timeout}, poll 10 ms"
        );
    } else if experimental {
        eprintln!(
            "Experimental single block: warning 15 s, critical immediate, reserve 2 GiB, swap growth and swap-outs 2 GiB each, H3 swap-ins 64 MiB, disk 50 GiB, timeout 300 s, poll 10 ms"
        );
    }
    if compare {
        let pool = std::env::var("H3_COMPARE_POOL")?;
        assert!(matches!(pool.as_str(), "exact" | "best"));
        gpu::set_exact_size(pool == "exact");
        eprintln!("Allocator comparison with {pool} fit");
    }
    initial.report("initial");
    guard.sample(4 * GIB);
    let (done, rx) = mpsc::channel::<()>();
    let pass_running = Arc::new(AtomicBool::new(false));
    let running = pass_running.clone();
    let monitor = std::thread::spawn(move || {
        let mut low = initial;
        let mut last = initial;
        let mut warning = Warning::default();
        let mut swap_rate = SwapRate {
            bytes: initial.swapins,
            ..Default::default()
        };
        let mut last_tick = Duration::ZERO;
        let mut previous = initial;
        let interval = Duration::from_millis(if live { 10 } else { 100 });
        loop {
            let s = Stats::read();
            let now = start.elapsed();
            let mut check = guard.check(s, 0);
            if policy == Policy::Sustained {
                check = check.and_then(|_| swap_rate.observe(now, s.swapins));
            }
            if experimental {
                check = check.and_then(|_| warning.observe(policy, s.pressure, now));
                let dt = (now - last_tick).as_secs_f64();
                if dt >= 1. || s.pressure != previous.pressure || check.is_err() {
                    let rate = |a: u64, b: u64| gib(a.saturating_sub(b)) * 1024. / dt.max(1e-6);
                    s.report(&format!(
                        "t={:.3}s, warning {:.3}s, system in/out {:.2}/{:.2} MiB/s, H3 in {:.2} MiB/s, cumulative system out {:.2} MiB",
                        now.as_secs_f64(), warning.since.map_or(0., |t| (now-t).as_secs_f64()),
                        rate(s.system_swapins, previous.system_swapins), rate(s.swapouts, previous.swapouts),
                        rate(s.swapins, previous.swapins), gib(s.swapouts.saturating_sub(guard.initial.swapouts))*1024.
                    ));
                    previous = s;
                    last_tick = now;
                }
            } else if live {
                if check.is_err() || s.footprint.abs_diff(last.footprint) >= GIB {
                    s.report(&format!(
                        "at {:.2}s, system swap-outs {:.2} MiB",
                        start.elapsed().as_secs_f64(),
                        gib(s.swapouts.saturating_sub(guard.initial.swapouts)) * 1024.
                    ));
                    last = s;
                }
            } else if check.is_err() {
                s.report("stop");
            }
            if let Err(reason) = check {
                stop(reason);
            }
            low.disk = low.disk.min(s.disk);
            low.available = low.available.min(s.available);
            low.swap = low.swap.max(s.swap);
            let limit = if vae_only {
                VAE_TIMEOUT
            } else if running.load(Ordering::Relaxed) {
                40 * 60
            } else {
                300
            };
            if elapsed + start.elapsed() >= Duration::from_secs(limit) {
                stop("benchmark time limit");
            }
            if !matches!(
                rx.recv_timeout(interval),
                Err(mpsc::RecvTimeoutError::Timeout)
            ) {
                eprintln!(
                    "Minimum disk {:.2} GiB, minimum free + file-backed {:.2} GiB, max swap {:.3} GiB",
                    gib(low.disk),
                    gib(low.available),
                    gib(low.swap)
                );
                break;
            }
        }
    });
    let result = if vae_only {
        probe_video_vae(guard, frames)
    } else {
        let resident = trial.map(|trial| Resident {
            guard,
            trial,
            reference: mode == "calibrate-max",
            frames,
            prompt,
            pass_running,
            completed: Cell::new(0),
            start,
        });
        probe(swap, frames, prompt, resident.as_ref())
    };
    drop(done);
    monitor.join().unwrap();
    Stats::read().report("after cleanup");
    eprintln!("Elapsed {:.2}s", start.elapsed().as_secs_f64());
    result
}

#[derive(PartialEq)]
enum Trial {
    Vae,
    Resident,
    Live(usize),
    Pass,
}

fn configuration(mode: &str) -> (Policy, Option<Trial>) {
    match mode {
        "calibrate" | "calibrate-prompt" | "calibrate-max" => {
            (Policy::Sustained, Some(Trial::Live(1)))
        }
        "vae" => (Policy::Sustained, Some(Trial::Vae)),
        "sustained-pass" => (Policy::Sustained, Some(Trial::Pass)),
        "log-pressure-pass" => (Policy::LogPressure, Some(Trial::Pass)),
        "apps-pass" => (Policy::Apps, Some(Trial::Pass)),
        "five" => (Policy::Apps, Some(Trial::Live(5))),
        "apps" => (Policy::Apps, Some(Trial::Live(1))),
        "experimental" => (Policy::Experimental, Some(Trial::Live(1))),
        "live" => (Policy::Live, Some(Trial::Live(1))),
        "resident" => (Policy::Standard, Some(Trial::Resident)),
        "pass" => (Policy::Standard, Some(Trial::Pass)),
        "allocator" | "compare" => (Policy::Live, None),
        _ => (Policy::Standard, None),
    }
}

#[test]
fn monitored_pass_uses_app_safeguards() {
    assert!(matches!(
        configuration("apps-pass"),
        (Policy::Apps, Some(Trial::Pass))
    ));
    assert!(matches!(
        configuration("pass"),
        (Policy::Standard, Some(Trial::Pass))
    ));
}

#[test]
fn consecutive_blocks_keep_app_safeguards_and_stop_before_the_pass() {
    assert!(matches!(
        configuration("five"),
        (Policy::Apps, Some(Trial::Live(5)))
    ));
    assert!(matches!(
        configuration("apps"),
        (Policy::Apps, Some(Trial::Live(1)))
    ));
}

pub(crate) struct Resident {
    reference: bool,
    frames: usize,
    prompt: usize,
    guard: Guard,
    trial: Trial,
    pass_running: Arc<AtomicBool>,
    completed: Cell<usize>,
    start: Instant,
}

impl Resident {
    fn rows(&self) -> usize {
        if self.reference {
            Target::MAX_TOKENS
        } else {
            full_resolution(self.frames).output_tokens() + self.prompt
        }
    }

    fn run(&self, w: &Weights, sampling: Sampling) -> native::Result<()> {
        let target = &full_resolution(self.frames);
        let mut tags = vec![1; self.prompt];
        let conditions = if self.reference {
            synthetic_references(&mut tags)
        } else {
            Vec::new()
        };
        let references = conditions.len() * IMAGE_TOKENS;
        target.check_budget(references, tags.len())?;
        assert_eq!(
            Layout::new(target, &tags, &conditions).rows.len(),
            self.rows()
        );
        eprintln!(
            "1344x768, {} frames, Turbo 4, {} synthetic conditioning tokens, {references} reference tokens",
            self.frames,
            tags.len()
        );
        self.guard.sample(4 * GIB).report("before setup");
        let text = Tensor::upload(tags.len(), 5120, |data| {
            for (i, value) in data.iter_mut().enumerate() {
                *value = gpu::bf(((i * 13 % 257) as f32 - 128.) / 128.);
            }
        });
        let (video, audio) = super::generate(
            w,
            text,
            &tags,
            &conditions,
            target,
            &mut crate::math::Noise(42),
            sampling,
            Some(self),
        )?;
        gpu::wait();
        if self.trial == Trial::Pass {
            assert!(self.pass_running.load(Ordering::Relaxed));
            assert_eq!(self.completed.get(), 50);
            assert_eq!(video.len(), 102816 * 96);
            assert_eq!(audio.len(), 1150 * 32);
            assert!(video.iter().chain(&audio).all(|v| v.is_finite()));
            self.guard
                .sample(0)
                .report("one pass complete, finite video and audio latents");
        } else {
            assert!(video.is_empty() && audio.is_empty());
        }
        Ok(())
    }

    pub(super) fn preload(&self, w: &Weights) {
        self.guard.sample(GIB).report("before weight preload");
        for i in 0..50 {
            self.guard.sample(GIB / 2);
            w.preload_block(i);
            if (i + 1) % 10 == 0 {
                gpu::wait();
                self.guard
                    .sample(0)
                    .report(&format!("loaded {} blocks", i + 1));
            }
        }
        gpu::trim();
        self.guard.sample(2 * GIB);
    }

    pub(super) fn before_block(&self, x: &Tensor) -> Result<(), String> {
        gpu::wait();
        assert_eq!((x.n, x.d), (self.rows(), 5376));
        let stats = self.guard.sample(0);
        stats.report("all 50 blocks and projected input");
        eprintln!(
            "Metal allocated {:.3} GiB",
            gib(unsafe { h3_gpu_bytes() } as u64)
        );
        if let Some(count) = self.live_blocks() {
            eprintln!(
                "Starting {count} consecutive main block(s) at {:.3}s with live monitoring.",
                self.start.elapsed().as_secs_f64()
            );
            return Ok(());
        }
        if self.guard.policy.monitors_apps() && self.trial == Trial::Pass {
            eprintln!("Starting one pass with live monitoring.");
            return Ok(());
        }
        eprintln!(
            "Allow {:.0} GiB workspace plus {:.0} GiB reserve, shortfall {:.3} GiB",
            gib(FULL_WORKSPACE),
            gib(RESERVE),
            gib((FULL_WORKSPACE + RESERVE).saturating_sub(stats.available))
        );
        self.guard
            .check(stats, FULL_WORKSPACE)
            .map_err(|reason| format!("before block 0: {reason}"))
    }

    pub(super) fn live_blocks(&self) -> Option<usize> {
        match self.trial {
            Trial::Live(count) => Some(count),
            _ => None,
        }
    }

    pub(super) fn progress(&self, i: usize, started: Instant) {
        if self.trial != Trial::Pass {
            return;
        }
        assert_eq!(self.completed.replace(i + 1), i);
        if self.guard.policy.monitors_apps() {
            gpu::wait();
            let seconds = started.elapsed().as_secs_f64();
            self.guard.sample(0).report(&format!(
                "Block {i} completed in {seconds:.3}s at {:.3}s",
                self.start.elapsed().as_secs_f64()
            ));
        } else if (i + 1).is_multiple_of(5) {
            gpu::wait();
            self.guard.sample(0).report(&format!(
                "block {}/50 after {:.2}s",
                i + 1,
                self.start.elapsed().as_secs_f64()
            ));
        }
    }

    pub(super) fn check_output(&self, i: usize, output: &mut Tensor) {
        assert_eq!((output.n, output.d), (self.rows(), 5376));
        assert!(
            output
                .rows_mut(0, output.n)
                .iter()
                .all(|&v| gpu::fp(v).is_finite()),
            "non-finite output at block {i}"
        );
        self.guard.sample(0).report(&format!(
            "Block {i} finite at {:.3}s",
            self.start.elapsed().as_secs_f64()
        ));
    }

    pub(super) fn continue_pass(&self, first: &mut Tensor) -> bool {
        self.check_output(0, first);
        if self.trial == Trial::Pass {
            self.guard.sample(GIB);
            self.pass_running.store(true, Ordering::Relaxed);
            eprintln!("Continuing through block 49 and both output heads");
        }
        self.trial == Trial::Pass
    }
}

#[test]
fn video_vae_uses_full_length_and_sustained_guards() {
    assert!(matches!(
        configuration("vae"),
        (Policy::Sustained, Some(Trial::Vae))
    ));
    assert_eq!(VAE_TIMEOUT, 900);
    let target = full_resolution(STAGES.last().unwrap().0);
    assert_eq!(target.grid.map(|v| v * 32), [768, 1344]);
    assert_eq!(target.frames, 345);
    assert_eq!(
        target.temporal() * target.grid.iter().product::<usize>() * 96,
        9_870_336
    );
}

fn probe_video_vae(guard: Guard, frames: usize) -> native::Result<()> {
    assert_eq!(frames, 345);
    let _pool = Pool::new();
    let _device = gpu::try_init()?;
    eprintln!("Verifying cached video VAE offline");
    let vae = model::vae(&model::cached(), "vae")?;
    let target = full_resolution(frames);
    let [height, width] = target.grid.map(|v| v * 32);
    let count = target.temporal() * target.grid.iter().product::<usize>() * 96;
    let mut rng = crate::math::Noise(0);
    let latents: Vec<_> = (0..count).map(|_| rng.normal()).collect();
    let frame_bytes = height * width * 4;
    guard
        .sample((frames * frame_bytes) as u64)
        .report("before video decode");
    eprintln!("VAE only: {width}x{height}, {frames} frames, {count} synthetic values, seed 0");
    let start = Instant::now();
    let pixels = crate::video::decode(&vae, &latents, &target);
    gpu::wait();
    let seconds = start.elapsed().as_secs_f64();
    guard.sample(0).report("after video decode");
    eprintln!("Video VAE decode {seconds:.3}s, {} bytes", pixels.len());
    gpu::trim();
    assert_eq!(gpu::recycled_bytes(), 0);
    assert_eq!(pixels.len(), frames * frame_bytes);
    // The decoder rejects non-finite channels before quantization.
    let mut previous = None;
    for (i, frame) in pixels.chunks_exact(frame_bytes).enumerate() {
        let (bgra, rest) = frame.as_chunks::<4>();
        assert!(rest.is_empty() && bgra.iter().all(|p| p[3] == 255));
        assert!(bgra.iter().any(|p| *p != bgra[0]), "constant frame {i}");
        assert!(previous != Some(frame), "duplicate frame {i}");
        previous = Some(frame);
    }
    eprintln!("Validated {frames} BGRA frames without writing media");
    drop(pixels);
    guard.sample(0).report("after dropping frames");
    Ok(())
}

fn probe(
    swap: u64,
    frames: usize,
    prompt: usize,
    resident: Option<&Resident>,
) -> native::Result<()> {
    let _pool = Pool::new();
    let _device = gpu::try_init()?;
    let cache = checkpoints::Cache::workspace(true)?;
    let reference = resident.is_some_and(|r| r.reference);
    let spec = Preset::Turbo4.select(reference, 1344 * 768);
    eprintln!(
        "Verifying cached {} transformer and {} offline",
        if reference { "Ref2VA" } else { "base" },
        spec.file
    );
    let shards = model::transformer(&model::cached(), reference)?;
    let mut w = Weights::open(&shards);
    let adapter = model::adapter(&cache, None, spec)?;
    let sampling = Sampling::load(&mut w, Some((spec, &adapter)), 0.)?;
    if let Some(probe) = resident {
        return probe.run(&w, sampling);
    }
    let t = times(&w, &schedule(5, spec.video_shift), &schedule(5, 3.));
    let table = w.linear(&t, "transformer_blocks.0.adaln_proj.linear");
    let out = w.linear(&t, "norm_out.linear");
    let omitted = w.remaining_block_bytes() + 49 * (table.n * table.d * 2) as u64;
    eprintln!(
        "Omitted resident weights and modulation tables for 49 blocks: {:.3} GiB",
        gib(omitted)
    );
    // Populate the two text refiner blocks' weight caches at a tiny size.
    let context = w.linear(&Tensor::new(42, 5120), "context_embedder");
    for i in 0..2 {
        block(
            &w,
            &context,
            &format!("token_refiner.refiner_blocks.{i}"),
            None,
            None,
            None,
        );
    }
    gpu::trim();

    let layout = layout(frames, prompt);
    let n = layout.rows.len();
    eprintln!("Stage {frames} frames, {prompt} prompt tokens, {n} total");
    // Reserve 2 GiB for fixed buffers and 224 KiB per row for temporary
    // activations, tiled projections, host readback and graph workspace.
    guarded(swap, 2 * GIB + 224 * 1024 * n as u64).report("before");
    measure(&w, &table, &out, layout, omitted, swap);
    gpu::trim();
    if frames == STAGES[0].0 {
        // Compare only after recording the peak, with the same watchdog.
        guarded(swap, GIB);
        check_output_tiles(&w, &out);
    }
    Ok(())
}

// Compare the actual BF16 words, including signed zeros, without another
// full-size host allocation. Use a fresh file for the exact-size control.
fn compare_output(path: &std::path::Path, values: &[u16], save: bool) -> std::io::Result<()> {
    use std::{
        fs::File,
        io::{Read, Write},
    };
    let mut file = if save {
        File::create_new(path)?
    } else {
        File::open(path)?
    };
    if !save {
        assert_eq!(file.metadata()?.len(), std::mem::size_of_val(values) as u64);
    }
    let mut buf = vec![0u8; 1 << 20];
    let mut differences = 0;
    for chunk in values.chunks(buf.len() / 2) {
        let bytes = &mut buf[..chunk.len() * 2];
        if save {
            for (pair, word) in bytes.as_chunks_mut::<2>().0.iter_mut().zip(chunk) {
                pair.copy_from_slice(&word.to_le_bytes());
            }
            file.write_all(bytes)?;
        } else {
            file.read_exact(bytes)?;
            differences += bytes
                .as_chunks::<2>()
                .0
                .iter()
                .zip(chunk)
                .filter(|(pair, word)| u16::from_le_bytes(**pair) != **word)
                .count();
        }
    }
    if !save {
        eprintln!(
            "{differences} of {} BF16 words differ from exact-size reuse",
            values.len()
        );
        assert_eq!(differences, 0);
    }
    Ok(())
}

fn measure(w: &Weights, table: &Tensor, out: &Tensor, layout: Layout, omitted: u64, swap: u64) {
    let n = layout.rows.len();
    let rows = Tensor::limits(&layout.rows);
    let cs = Tensor::phases(n, 96, |i, j| {
        layout.positions[i][j / 16] * 10000f32.powf(-((j % 16) as f32) / 16.)
    });
    let input = Tensor::upload(n, 5376, |data| {
        for (i, value) in data.iter_mut().enumerate() {
            *value = gpu::bf(((i * 13 % 257) as f32 - 128.) / 128.);
        }
    });
    let x = Tensor::new(n, 5376);
    input.copy_to(0, &x, 0, n);
    gpu::wait();
    drop(input);
    let m = Mod {
        table,
        rows: &rows,
        base: 0,
        stride: 6 * x.d,
    };
    let evaluate = || block(w, &x, "transformer_blocks.0", Some(&cs), Some(m), None);
    let mode = std::env::var("H3_MEMORY_PROBE").unwrap_or_default();
    if matches!(mode.as_str(), "profile" | "allocator" | "compare") {
        let mut y = if mode != "profile" {
            gpu::allocator::run(evaluate)
        } else {
            gpu::profile::run(evaluate)
        };
        guarded(swap, 0).report("after profile");
        assert_eq!((y.n, y.d), (n, 5376));
        assert!(y.rows_mut(0, n).iter().all(|&v| gpu::fp(v).is_finite()));
        eprintln!("All {} block output values are finite", y.n * y.d);
        if mode == "compare" {
            let path = std::env::var_os("H3_COMPARE_FILE").unwrap();
            let save = std::env::var("H3_COMPARE_POOL").unwrap() == "exact";
            compare_output(std::path::Path::new(&path), y.rows_mut(0, n), save).unwrap();
        }
        return;
    }
    let start = Instant::now();
    let y = evaluate();
    drop(x);
    gpu::wait();
    let seconds = start.elapsed().as_secs_f64();
    eprintln!(
        "Block 0: {seconds:.3}s, Metal allocated {:.3} GiB",
        gib(unsafe { h3_gpu_bytes() } as u64)
    );
    let block_stats = guarded(swap, 0);
    block_stats.report("after block");
    // Keep the original full-head reserve check for comparable safety margins.
    let video_rows = n - layout.video;
    guarded(swap, video_rows as u64 * (5376 * 12 + 96 * 4));

    let m = Mod {
        table: out,
        rows: &rows,
        base: 0,
        stride: 0,
    };
    let proj = Linear::load(w, "proj_out");
    let mut count = 0;
    let start = Instant::now();
    project_output(
        &y,
        layout.video..n,
        w.get("norm_out.norm.weight"),
        &m,
        &proj,
        |tile| {
            assert!(tile.iter().all(|v| v.is_finite()));
            count += tile.len();
        },
    );
    assert_eq!(count, video_rows * 96);
    let stats = guarded(swap, 0);
    stats.report("after video head");
    eprintln!(
        "Video projection: {:.3}s, peak increase {:.3} GiB",
        start.elapsed().as_secs_f64(),
        gib(stats.peak - block_stats.peak)
    );
    drop(y);
    measure_next_input(w, &layout, omitted, swap);
}

// Model the start of the next pass with the block's recycled buffers still
// live. Measure the tiled path first, then the old path on the same storage.
// The old path can only raise the process peak, so record both separately.
fn measure_next_input(w: &Weights, layout: &Layout, omitted: u64, swap: u64) {
    let n = layout.rows.len();
    let audio_rows = layout.video - layout.audio;
    let video_rows = n - layout.video;
    let full_scratch = video_rows as u64 * 5376 * 6;
    guarded(swap, full_scratch + n as u64 * 5376 * 2 + GIB / 4);
    let audio_proj = Linear::load(w, "audio_proj_in");
    let video_proj = Linear::load(w, "proj_in");
    let mut seed = 42u32;
    let mut latents = |count| {
        (0..count)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32) as f32 / i32::MAX as f32
            })
            .collect::<Vec<_>>()
    };
    let audio = latents(audio_rows * 32);
    let video = latents(video_rows * 96);
    let inputs = [
        (layout.audio, &audio, &audio_proj, audio_rows),
        (layout.video, &video, &video_proj, video_rows),
    ];
    let prefix = Tensor::upload(layout.audio, 5376, |data| data.fill(gpu::bf(0.25)));
    let mut x = Tensor::new(n, 5376);
    let before = guarded(swap, full_scratch);
    before.report("before next input");
    let start = Instant::now();
    prefix.copy_to(0, &x, 0, prefix.n);
    for (offset, data, proj, count) in inputs {
        assert_eq!(project_input(&mut x, offset, data, proj), count);
    }
    gpu::wait();
    let tiled_time = start.elapsed();
    let tiled = guarded(swap, full_scratch);
    tiled.report("after tiled input");
    assert!(x.rows_mut(0, prefix.n).iter().all(|&v| v == gpu::bf(0.25)));

    let mut original_time = Duration::ZERO;
    let start = Instant::now();
    prefix.copy_to(0, &x, 0, prefix.n);
    original_time += start.elapsed();
    for (offset, data, proj, count) in inputs {
        let start = Instant::now();
        let mut original = Tensor::floats(&proj.apply(data), 5376);
        gpu::wait();
        original_time += start.elapsed();
        // Compare shared buffers in place, before the original copy overwrites
        // the tiled result. Keep the comparison out of the timing.
        assert_eq!(original.n, count);
        let differences = original
            .rows_mut(0, count)
            .iter()
            .zip(x.rows_mut(offset, count).iter())
            .filter(|(a, b)| a != b)
            .count();
        eprintln!(
            "Input at row {offset}: {differences} of {} BF16 values differ",
            count * x.d
        );
        assert_eq!(differences, 0);
        let start = Instant::now();
        original.copy_to(0, &x, offset, count);
        original_time += start.elapsed();
    }
    let start = Instant::now();
    gpu::wait();
    original_time += start.elapsed();
    let original = guarded(swap, 0);
    original.report("after original input");
    eprintln!(
        "Input projection: original {:.3}s, tiled {:.3}s",
        original_time.as_secs_f64(),
        tiled_time.as_secs_f64()
    );
    eprintln!(
        "{n} tokens: original {:.3} GiB, tiled {:.3} GiB, saved {:.3} GiB. Estimated with omitted blocks: {:.3} -> {:.3} GiB",
        gib(original.peak),
        gib(tiled.peak),
        gib(original.peak - tiled.peak),
        gib(original.peak + omitted),
        gib(tiled.peak + omitted)
    );
}

// Original whole-head computation on bounded synthetic data with real weights.
// Cover nonzero input offsets, later diffusion steps and a partial final tile.
fn check_output_tiles(w: &Weights, out: &Tensor) {
    let norm = w.get("norm_out.norm.weight");
    let x = Tensor::upload(2 * PROJECTION_TILE_ROWS + 73, 5376, |data| {
        let mut seed = 42u32;
        for v in data {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = gpu::bf((seed as i32) as f32 / i32::MAX as f32);
        }
    });
    let rows = Tensor::limits(&vec![0; x.n]);
    for (name, index, count) in [
        ("proj_out", 0, PROJECTION_TILE_ROWS),
        ("proj_out", 4, 2 * PROJECTION_TILE_ROWS + 32),
        ("proj_out", 8, PROJECTION_TILE_ROWS + 1),
        ("audio_proj_out", 5, 1150),
    ] {
        let proj = Linear::load(w, name);
        let m = Mod {
            table: out,
            rows: &rows,
            base: index * out.d,
            stride: 0,
        };
        let z = Tensor::new(count, x.d);
        x.copy_to(17, &z, 0, count);
        let z = z.rms_h3(norm);
        let values: Vec<_> = m
            .apply(&z, None, 0)
            .read()
            .into_iter()
            .map(gpu::fp)
            .collect();
        let expected = proj.apply(&values);
        let mut actual = Vec::new();
        project_output(&x, 17..17 + count, norm, &m, &proj, |tile| {
            actual.extend_from_slice(tile)
        });
        assert_eq!(actual.len(), expected.len());
        let differences = actual
            .iter()
            .zip(&expected)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        eprintln!(
            "{name}, {count} rows: {differences} of {} FP32 values differ",
            expected.len()
        );
        assert_eq!(differences, 0);
    }
}
