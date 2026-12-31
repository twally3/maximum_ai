#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    First,
    Last,
    Image,
    Video,
    Audio,
}
pub struct Target {
    pub grid: [usize; 2],
    pub frames: usize,
    pub steps: usize,
    pub max_tokens: usize,
}
impl Target {
    pub const MAX_TOKENS: usize = 131_072;

    pub fn temporal(&self) -> usize {
        self.frames / 17 * 5 + 2
    }
    pub fn samples(&self) -> usize {
        (self.frames * 5 + 1) / 3
    }

    pub fn video_tokens(&self) -> usize {
        self.grid.iter().product::<usize>() * self.temporal()
    }
    pub fn output_tokens(&self) -> usize {
        self.video_tokens() + self.samples() * 2
    }
    pub fn check_budget(&self, references: usize, conditioning: usize) -> Result<(), String> {
        self.check_limits(references, conditioning, self.max_tokens)
    }

    pub fn check_limits(
        &self,
        references: usize,
        conditioning: usize,
        limit: usize,
    ) -> Result<(), String> {
        if conditioning > 16384 {
            return Err("Over 16384 conditioning tokens. Reduce prompt length, --ref-edge or reference count.".into());
        }
        Self::check_total(self.output_tokens() + references + conditioning, limit)
    }

    pub fn check_packed(&self, total: usize) -> Result<(), String> {
        Self::check_total(total, self.max_tokens)
    }

    fn check_total(total: usize, limit: usize) -> Result<(), String> {
        if limit == 0 {
            #[cfg(h3_cuda)]
            return Err("Insufficient free CUDA memory for the automatic H3 budget".into());
            #[cfg(not(h3_cuda))]
            return Err("Insufficient unified memory for the automatic H3 budget. The estimated minimum is 28 GiB plus the system reserve.".into());
        }
        if total > limit {
            return Err(format!(
                "{total} packed tokens exceed the {limit}-token memory budget. Reduce dimensions, duration or reference size, or review --max-tokens with --dry-run."
            ));
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Preset {
    Turbo4,
    Turbo8,
    Pdd,
}

#[derive(Clone, Copy)]
pub struct Spec {
    pub file: &'static str,
    pub video_shift: f32,
    pub preset: Preset,
}
impl Preset {
    pub fn passes(self) -> usize {
        match self {
            Self::Turbo4 => 4,
            _ => 8,
        }
    }
    pub fn select(self, reference: bool, pixels: usize) -> Spec {
        let large = pixels > 960 * 544;
        // The newer 8-step FL2VA v1.2 uses 12/3 even at 768p. Earlier
        // native adapters use 6/3. Reference weights are a separate partition.
        let (file, video_shift) = match (self, reference, large) {
            (Self::Turbo4, false, false) => ("minimax_h3_fl2v_turbo_4step_v0.1.safetensors", 12.),
            (Self::Turbo4, false, true) => {
                ("minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16.safetensors", 6.)
            }
            (Self::Turbo8, false, false) => {
                ("minimax_h3_fl2v_turbo_8step_v1.0_bf16.safetensors", 12.)
            }
            (Self::Turbo8, false, true) => (
                "minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors",
                12.,
            ),
            (Self::Turbo4, true, _) => ("minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors", 12.),
            (Self::Turbo8, true, _) => (
                "minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors",
                6.,
            ),
            (Self::Pdd, false, _) => ("MiniMax-H3-FL2VA-Acc-8Step.safetensors", 12.),
            (Self::Pdd, true, _) => ("MiniMax-H3-Ref2VA-Acc-8Step.safetensors", 12.),
        };
        Spec {
            file,
            video_shift,
            preset: self,
        }
    }
}
