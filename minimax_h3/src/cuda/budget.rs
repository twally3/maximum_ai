//! Estimate device allocations separately from host-side model files.
use crate::{Request, Target};
const GIB: usize = 1 << 30;

pub(crate) fn memory() -> Result<(usize, usize), String> {
    unsafe extern "C" {
        fn h3_cuda_info(free: *mut usize, total: *mut usize) -> bool;
    }
    let (mut free, mut total) = (0, 0);
    if !unsafe { h3_cuda_info(&mut free, &mut total) } {
        return Err("H3 requires a CUDA GPU with SM 80+ and memory pool support".into());
    }
    Ok((free, total))
}

// Q/K/V, attention output, hidden states, normalization, skip and pooled
// temporaries. FFN tiles and expanded projections are bounded independently.
fn per_token(cache: bool) -> usize {
    160 * 1024 + if cache { 2 * 5376 * 2 } else { 0 }
}

pub(super) fn weight_cache(n: usize, cache: bool) -> Result<usize, String> {
    // Query after loading adapters, time tables and refiner weights.
    let free = memory()?.0;
    let budget = free.saturating_sub(3 * GIB + n * per_token(cache));
    eprintln!(
        "CUDA packed weight cache limit {:.2} GiB",
        budget as f64 / GIB as f64
    );
    Ok(budget)
}

pub struct Plan {
    free: usize,
    total: usize,
    pub budget: Budget,
}
pub struct Budget(usize);
impl Budget {
    pub fn automatic(&self) -> usize {
        self.0.min(Target::MAX_TOKENS)
    }
}
impl Plan {
    pub fn detect(r: &Request) -> native::Result<Self> {
        let (free, total) = memory()?;
        Ok(Self::from_memory(r, free, total))
    }
    fn from_memory(r: &Request, free: usize, total: usize) -> Self {
        // One modulation table for every step, block and timestep variant.
        let tables = (r.target.steps - 1) * 50 * 4 * 3 * 6 * 5376 * 2;
        // Allow 3 GiB for tiled projections and expanded weights, plus
        // 2 GiB for the refiner, persistent tables, library and driver.
        let reserve = 5 * GIB + tables + if r.adapter.is_some() { 2 * GIB } else { 0 };
        let budget = Budget(
            free.saturating_sub(reserve) / per_token(r.cache_threshold > 0. && r.target.steps > 6),
        );
        Self {
            free,
            total,
            budget,
        }
    }
    pub fn report(&self, r: &Request, references: usize, conditioning: Option<usize>) {
        let t = &r.target;
        let n = t.output_tokens() + references + conditioning.unwrap_or(1);
        let mode = if r.auto_budget { "auto" } else { "manual" };
        if r.dry_run {
            println!(
                "CUDA memory      {:.2} GiB free of {:.2} GiB",
                self.free as f64 / GIB as f64,
                self.total as f64 / GIB as f64
            );
            println!(
                "Output           {}×{}, {} frames at 24 fps",
                t.grid[1] * 32,
                t.grid[0] * 32,
                t.frames
            );
            println!(
                "Adapter          {} ({} passes)",
                r.adapter.map_or("base", |s| s.file),
                t.steps - 1
            );
            println!(
                "Output tokens    {} video + {} audio",
                t.video_tokens(),
                2 * t.samples()
            );
            println!("Reference tokens {references}");
            if let Some(c) = conditioning {
                println!("Conditioning     {c} tokens including prompt and vision");
                println!("Required tokens  {n}");
            } else {
                println!(
                    "Required tokens  at least {n} (tokenizer not cached, conditioning unknown)"
                );
            }
            println!("Token budget     {} ({mode})", t.max_tokens);
            println!(
                "Automatic limit  {} (estimated, streaming weights)",
                self.budget.automatic()
            );
            if n > t.max_tokens {
                println!("Over budget by   {} tokens", n - t.max_tokens);
            }
        }
        if n > self.budget.automatic() {
            eprintln!("Warning: {n} tokens exceed the estimated CUDA memory budget");
        }
    }
}

#[test]
fn budget_accounts_for_steps_adapters_and_residuals() {
    let capacity = |opts: &str, gib| {
        let args = format!("t2va --prompt pan {opts}");
        let r = Request::parse(
            &args
                .split_whitespace()
                .map(String::from)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        Plan::from_memory(&r, gib * GIB, 48 * GIB)
            .budget
            .automatic()
    };
    assert_eq!(capacity("", 4usize), 0);
    assert_eq!(capacity("", 48), Target::MAX_TOKENS);
    let budget = capacity("--steps 9", 22);
    assert!(budget > 37_752);
    assert!(capacity("--steps 101", 22) < budget);
    assert!(capacity("--adapter turbo-8", 22) < budget);
    assert!(capacity("--cache-threshold 0.1 --steps 9", 22) < budget);
}

// Leave room for pinned transfer buffers, activations and other processes.
// Do not assume host MemAvailable is usable inside a constrained container.
pub(crate) fn host_cache() -> usize {
    let available = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|info| {
            info.lines().find_map(|l| {
                l.strip_prefix("MemAvailable:")?
                    .split_whitespace()
                    .next()?
                    .parse::<usize>()
                    .ok()
            })
        })
        .unwrap_or(0)
        .saturating_mul(1024);
    let limit = |name| {
        std::fs::read_to_string(format!("/sys/fs/cgroup/memory.{name}"))
            .ok()?
            .trim()
            .parse::<usize>()
            .ok()
    };
    let available = if let Some(max) = limit("max") {
        available.min(max.saturating_sub(limit("current").unwrap_or(max)))
    } else {
        available
    };
    (available.saturating_sub(4 * GIB) / 2).min(12 * GIB)
}

// Leave room for Qwen, two sets of transfer slots, adapters, expansion and
// both temporary pools. Large prompts and reference encoders run serially.
pub(crate) fn can_overlap(steps: usize) -> bool {
    let tables = (steps - 1) * 50 * 4 * 3 * 6 * 5376 * 2;
    memory().is_ok_and(|(free, _)| free >= 14 * GIB + tables) && host_cache() >= 2 * GIB
}
