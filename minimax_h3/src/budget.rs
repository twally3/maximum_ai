//! H3 Q8 process footprint model. See the single-block calibration and
//! sustained full pass in BASELINE.md. No allocation is made for unused tokens.
use crate::Target;
#[cfg(h3_metal)]
use native::runtime::MetalMemory;

const GIB: u64 = 1 << 30;
// Evidence for warnings only. Never feed these sizes into budget selection.
#[cfg(h3_metal)]
const TESTED_TEXT_BLOCK: usize = 108_062;
#[cfg(h3_metal)]
const TESTED_REFERENCE_BLOCK: usize = 131_072;
#[cfg(h3_metal)]
const TESTED_PASS: usize = 104_008;
// Round the measured intercept up and allow for the higher footprint in
// later blocks. Use the smaller 512x288 render to bound the low end.
const BASE: u64 = 26 * GIB;
const FLOOR: u64 = 28 * GIB;
const PER_TOKEN: u64 = 112 * 1024;

pub(crate) struct Budget {
    usable: u64,
    per_token: u64,
}

impl Budget {
    pub fn new(physical: u64, residual: bool) -> Self {
        // Keep hardware selection independent of calibration coverage, other
        // applications, memory pressure and the instantaneous file cache.
        let reserve = (physical / 8).max(4 * GIB);
        // ResidualCache retains two BF16 tensors of width 5376.
        let per_token = PER_TOKEN + if residual { 2 * 5376 * 2 } else { 0 };
        Self {
            usable: physical.saturating_sub(reserve),
            per_token,
        }
    }

    fn capacity(&self) -> usize {
        if self.usable < FLOOR {
            return 0;
        }
        ((self.usable - BASE) / self.per_token) as usize
    }

    pub fn automatic(&self) -> usize {
        self.capacity().min(Target::MAX_TOKENS)
    }

    pub fn peak(&self, tokens: usize) -> u64 {
        FLOOR.max(BASE + tokens as u64 * self.per_token)
    }
}

#[cfg(h3_metal)]
pub(crate) struct Plan {
    memory: MetalMemory,
    name: String,
    long_sdpa: bool,
    pub budget: Budget,
}

#[cfg(h3_metal)]
impl Plan {
    pub fn detect(r: &crate::Request) -> native::Result<Self> {
        unsafe extern "C" {
            fn h3_default_long_sdpa() -> bool;
        }
        let memory = native::runtime::metal_memory()
            .ok_or_else(|| native::invalid("No compatible Metal device available"))?;
        if memory.physical == 0 && r.auto_budget {
            return Err(native::invalid(
                "Cannot determine physical memory for --max-tokens auto. Supply a numeric --max-tokens value.",
            ));
        }
        let name = native::tensor::metal_name().unwrap_or_default();
        let long_sdpa = unsafe { h3_default_long_sdpa() };
        let budget = Budget::new(
            memory.physical,
            r.cache_threshold > 0. && r.target.steps > 6,
        );
        Ok(Self {
            memory,
            name,
            long_sdpa,
            budget,
        })
    }

    pub fn report(&self, r: &crate::Request, references: usize, conditioning: Option<usize>) {
        let target = &r.target;
        let total = target.output_tokens() + references + conditioning.unwrap_or(1);
        let peak = self.budget.peak(total);
        let gib = |b: u64| b as f64 / GIB as f64;
        let mem = self.memory;
        let mode = if r.auto_budget { "auto" } else { "manual" };
        if r.dry_run {
            let level = match mem.pressure {
                1 => "normal",
                2 => "warning",
                4 => "critical",
                _ => "unknown",
            };
            println!("Device           {}", self.name);
            println!(
                "Physical memory  {:.2} GiB (unified {})",
                gib(mem.physical),
                mem.unified
            );
            println!(
                "Metal recommended working set  {:.2} GiB",
                gib(mem.recommended)
            );
            println!(
                "Free + file-backed  {:.2} GiB, pressure {level}",
                gib(mem.available)
            );
            println!(
                "Long attention   {}",
                if self.long_sdpa {
                    "grouped SDPA"
                } else {
                    "streamed"
                }
            );
            println!(
                "Usable memory    {:.2} GiB after reserve",
                gib(self.budget.usable)
            );
            println!("Hardware estimate  {} tokens", self.budget.capacity());
            println!("Implementation limit  {} tokens", Target::MAX_TOKENS);
            println!(
                "Output           {}×{}, {} frames at 24 fps ({:.3} s)",
                target.grid[1] * 32,
                target.grid[0] * 32,
                target.frames,
                target.frames as f64 / 24.
            );
            println!(
                "Adapter          {} ({} passes)",
                r.adapter.map_or("base", |s| s.file),
                target.steps - 1
            );
            println!(
                "Output tokens    {} video + {} audio",
                target.video_tokens(),
                2 * target.samples()
            );
            println!("Reference tokens {references}");
            if let Some(n) = conditioning {
                println!("Conditioning     {n} tokens including prompt and vision");
                println!("Required tokens  {total}");
            } else {
                println!(
                    "Required tokens  at least {total} (tokenizer not cached, conditioning unknown)"
                );
            }
            println!("Token budget     {} ({mode})", target.max_tokens);
            if !r.auto_budget {
                println!("Automatic limit  {}", self.budget.automatic());
            }
            if conditioning.is_some() {
                if total <= target.max_tokens {
                    println!("Unused tokens    {}", target.max_tokens - total);
                } else {
                    println!(
                        "Over budget by   {} token{}",
                        total - target.max_tokens,
                        if total - target.max_tokens == 1 {
                            ""
                        } else {
                            "s"
                        }
                    );
                }
            }
            println!(
                "Estimated transformer peak  {:.2} GiB{}",
                gib(peak),
                if conditioning.is_some() {
                    ""
                } else {
                    " at the minimum token count"
                }
            );
            println!(
                "Physical headroom  {:.2} GiB before other workloads",
                gib(mem.physical) - gib(peak)
            );
        } else {
            eprintln!(
                "H3 memory estimate {:.2} GiB for {total}/{} tokens ({mode})",
                gib(peak),
                target.max_tokens
            );
        }
        if r.reference {
            eprintln!(
                "Warning: Ref2VA calibration covered one block at {TESTED_REFERENCE_BLOCK} tokens with synthetic image references. A complete reference pass remains unverified."
            );
        } else if total > TESTED_TEXT_BLOCK {
            eprintln!(
                "Warning: {total} tokens exceed the largest text-only single-block calibration ({TESTED_TEXT_BLOCK}). The memory estimate is extrapolated."
            );
        } else if total > TESTED_PASS {
            eprintln!(
                "Warning: above {TESTED_PASS} tokens only a single transformer block was tested."
            );
        }
        if !mem.unified
            || mem.physical != 48 * GIB
            || self.name != "Apple M3 Max"
            || !self.long_sdpa
            || r.adapter.is_none_or(|s| s.preset != crate::Preset::Turbo4)
            || (references > 0 && !r.reference)
        {
            eprintln!(
                "Warning: calibration used a 48 GiB M3 Max, grouped attention and Turbo 4. This configuration is unverified."
            );
        }
        if total > self.budget.automatic() && !r.auto_budget {
            eprintln!(
                "Warning: request exceeds the automatic budget of {} tokens",
                self.budget.automatic()
            );
        }
        if mem.pressure > 1 || (mem.available > 0 && mem.available < peak + 2 * GIB) {
            eprintln!(
                "Warning: current memory pressure or available memory indicates limited headroom. Close other apps if needed."
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_the_implementation_maximum_caps_hardware_capacity() {
        let budget = |gib| Budget::new(gib * GIB, false);
        assert_eq!(budget(0_u64).automatic(), 0);
        assert_eq!(budget(24).automatic(), 0);
        assert_eq!(budget(32).automatic(), 18_724);
        // Between the former fallback and calibration ceilings.
        assert_eq!(budget(40).automatic(), 84_260);
        assert_eq!(budget(44).automatic(), 117_028);
        assert_eq!(budget(48).capacity(), 149_796);
        assert_eq!(budget(48).automatic(), Target::MAX_TOKENS);
        assert_eq!(budget(64).automatic(), Target::MAX_TOKENS);
        let cached = Budget::new(48 * GIB, true);
        assert!(cached.automatic() < Target::MAX_TOKENS);
        assert!(cached.peak(cached.automatic()) <= 42 * GIB);
        assert!(cached.peak(cached.automatic() + 1) > 42 * GIB);
    }

    #[test]
    fn estimated_peak_covers_calibration_and_full_pass() {
        let b = Budget::new(48 * GIB, false);
        for (tokens, peak) in [
            (7172, 26.102),
            (17364, 27.245),
            (37752, 28.600),
            (65536, 31.154),
            (88718, 33.375),
            (104008, 36.646),
            (108062, 35.433),
            (131072, 37.946),
        ] {
            assert!(b.peak(tokens) as f64 >= peak * GIB as f64);
        }
        let target = Target {
            grid: [24, 42],
            frames: 345,
            steps: 5,
            max_tokens: b.automatic(),
        };
        assert_eq!(b.peak(Target::MAX_TOKENS), 40 * GIB);
        assert!(target.check_budget(0, 4097).is_ok());
        assert!(target.check_budget(10_722, 16_384).is_ok());
        assert!(target.check_budget(10_723, 16_384).is_err());
        assert!(target.check_budget(0, 16_385).is_err());
    }
}
