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
    pub const DEFAULT_TOKENS: usize = 65_536;
    pub const MAX_TOKENS: usize = 131_072;

    pub fn temporal(&self) -> usize {
        self.frames / 17 * 5 + 2
    }
    pub fn samples(&self) -> usize {
        (self.frames * 5 + 1) / 3
    }

    pub fn check_budget(&self, references: usize, conditioning: usize) -> Result<(), String> {
        if conditioning > 16384 {
            return Err("Over 16384 conditioning tokens. Reduce prompt length, --ref-edge or reference count.".into());
        }
        let target = self.samples() * 2 + self.grid.iter().product::<usize>() * self.temporal();
        self.check_packed(target + references + conditioning)
    }

    pub fn check_packed(&self, total: usize) -> Result<(), String> {
        if total > self.max_tokens {
            return Err(format!(
                "{total} packed tokens exceed the {}-token memory budget. Reduce dimensions, duration or reference size.",
                self.max_tokens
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
