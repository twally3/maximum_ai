use native::{
    Result, invalid,
    json::{self, Value},
    runtime::Backend,
};
use std::path::PathBuf;

// The widest DiT activation is the fused gate and up projection. Prefix and
// target are projected separately, with only the target scaled by batch size.
pub(crate) const MAX_TENSOR_ELEMENTS: usize = i32::MAX as usize;
pub(crate) const MAX_DIT_TOKENS: usize = MAX_TENSOR_ELEMENTS / (2 * 12_288);

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Precision {
    #[default]
    Bf16,
    Q8,
    Q4,
}
impl std::str::FromStr for Precision {
    type Err = native::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "bf16" => Ok(Self::Bf16),
            "q8" => Ok(Self::Q8),
            "q4" => Ok(Self::Q4),
            _ => Err(invalid("Expected bf16, q8 or q4 weights")),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Attention {
    #[default]
    Full,
    Merge,
}

/// Implementation of full target attention, selected when the session opens.
/// Merged queries and prefix attention use their own paths.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Sdpa {
    #[default]
    MpsGraph,
    Metal,
}

impl std::str::FromStr for Sdpa {
    type Err = native::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "mpsgraph" => Ok(Self::MpsGraph),
            "metal" => Ok(Self::Metal),
            _ => Err(invalid(format!(
                "Expected mpsgraph or metal for --sdpa, got {s:?}"
            ))),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Reuse {
    #[default]
    Off,
    Light,
    Balanced,
    Taylor,
}

#[derive(Clone, Debug)]
pub struct LoadOptions {
    pub model: PathBuf,
    pub revision: Option<String>,
    pub local_files_only: bool,
    pub backend: Backend,
    pub precision: Precision,
    pub sdpa: Sdpa,
}

#[derive(Clone, Debug)]
pub struct Request {
    pub prompt: String,
    pub images: Vec<PathBuf>,
    pub size: Option<(usize, usize)>,
    pub resolution: usize,
    /// First seed. Variation i (zero-based) uses seed + i.
    pub seed: u32,
    /// Number of distinct seeds to render with the same conditioning.
    pub variations: usize,
    /// Maximum variations denoised together. Defaults to one to limit memory use.
    pub batch_size: usize,
    pub steps: usize,
    pub output: PathBuf,
    pub repeat: usize,
    pub attention: Attention,
    pub cache: Reuse,
}
impl Default for Request {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            images: vec![],
            size: None,
            resolution: 1024,
            seed: 42,
            variations: 1,
            batch_size: 1,
            steps: 40,
            output: "outputs/qwen_image.png".into(),
            repeat: 1,
            attention: Attention::Full,
            cache: Reuse::Off,
        }
    }
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            model: crate::releases::TURBO.id.into(),
            revision: None,
            local_files_only: false,
            backend: Backend::Auto,
            precision: Precision::Bf16,
            sdpa: Sdpa::default(),
        }
    }
}
fn preset(r: &str) -> Option<(usize, usize)> {
    Some(match r {
        "1:1" => (2048, 2048),
        "4:3" => (2400, 1792),
        "3:4" => (1792, 2400),
        "3:2" => (2528, 1696),
        "2:3" => (1696, 2528),
        "16:9" => (2752, 1536),
        "9:16" => (1536, 2752),
        _ => return None,
    })
}

impl Request {
    /// Output for a zero-based variation. Multiple outputs use one-based suffixes.
    /// Call after validation with an index in `0..self.variations`.
    pub fn variation_output(&self, index: usize) -> PathBuf {
        assert!(index < self.variations);
        if self.variations == 1 {
            return self.output.clone();
        }
        let mut name = self.output.file_stem().unwrap().to_owned();
        name.push(format!("_{}", index + 1));
        if let Some(extension) = self.output.extension() {
            name.push(".");
            name.push(extension);
        }
        self.output.with_file_name(name)
    }

    pub fn from_json(line: &str) -> Result<Self> {
        let json = json::parse(line)?;
        let root = json.object()?;
        if !root.contains_key("output") {
            return Err(invalid("Expected an output path"));
        }
        let mut args = Vec::new();
        for (key, v) in root {
            match (key.as_str(), v) {
                ("images", Value::Array(images)) => {
                    for image in images {
                        args.push(("--image".into(), image.string()?.to_owned()));
                    }
                }
                (
                    "prompt" | "output" | "size" | "ratio" | "cache" | "attention",
                    Value::String(s),
                ) => args.push((format!("--{key}"), s.clone())),
                (
                    "steps" | "resolution" | "seed" | "variations" | "batch_size",
                    Value::Number(_),
                ) => args.push((format!("--{}", key.replace('_', "-")), v.f64()?.to_string())),
                _ => return Err(invalid(format!("Unknown field or invalid value for {key}"))),
            }
        }
        Self::from_args(args)
    }
    pub fn from_args(args: impl IntoIterator<Item = (String, String)>) -> Result<Self> {
        let mut o = Self::default();
        for (key, v) in args {
            let bad_value = || invalid(format!("Invalid {key} value {v}"));
            match key.as_str() {
                "--prompt" => o.prompt = v,
                "--image" => o.images.push(v.into()),
                "--ratio" | "--size" => {
                    if o.size.is_some() {
                        return Err("Choose one of --size and --ratio".into());
                    }
                    o.size = Some(if key == "--ratio" {
                        preset(&v).ok_or_else(bad_value)?
                    } else {
                        let (w, h) = v.split_once('x').ok_or_else(bad_value)?;
                        (
                            w.parse().map_err(|_| bad_value())?,
                            h.parse().map_err(|_| bad_value())?,
                        )
                    });
                }
                "--steps" => o.steps = v.parse().map_err(|_| bad_value())?,
                "--resolution" => o.resolution = v.parse().map_err(|_| bad_value())?,
                "--attention" => {
                    o.attention = match v.as_str() {
                        "full" => Attention::Full,
                        "merge" => Attention::Merge,
                        _ => return Err(bad_value()),
                    }
                }
                "--cache" => {
                    o.cache = match v.as_str() {
                        "off" => Reuse::Off,
                        "taylor" => Reuse::Taylor,
                        "light" => Reuse::Light,
                        "balanced" => Reuse::Balanced,
                        _ => return Err(bad_value()),
                    }
                }
                "--seed" => o.seed = v.parse().map_err(|_| bad_value())?,
                "--variations" => o.variations = v.parse().map_err(|_| bad_value())?,
                "--batch-size" => o.batch_size = v.parse().map_err(|_| bad_value())?,
                "--output" => o.output = v.into(),
                "--repeat" => o.repeat = v.parse().map_err(|_| bad_value())?,
                _ => return Err(invalid(format!("Unknown option {key}"))),
            }
        }

        o.validate()?;
        Ok(o)
    }

    pub(crate) fn checked_batch_size(&self, tokens: usize) -> Result<usize> {
        let batch = self.batch_size.min(self.variations);
        let max = MAX_DIT_TOKENS / tokens;
        if batch > max {
            return Err(invalid(format!(
                "Batch size {batch} exceeds the maximum of {max} for {tokens} tokens per image. Reduce --batch-size or image size."
            )));
        }
        Ok(batch)
    }

    pub fn validate(&self) -> Result<()> {
        if self.prompt.is_empty() || self.prompt.contains('\0') {
            return Err(invalid("Provide a nonempty prompt without NUL characters"));
        }
        if self.output.as_os_str().is_empty()
            || self
                .images
                .iter()
                .chain([&self.output])
                .any(|p| p.as_os_str().as_encoded_bytes().contains(&0))
        {
            return Err(invalid("Invalid image path"));
        }
        if self.images.len() > 10 {
            return Err("At most 10 reference images are supported".into());
        }
        if self.variations == 0 {
            return Err(invalid("Use a positive variation count"));
        }
        if self.batch_size == 0 {
            return Err(invalid("Use a positive batch size"));
        }
        if self.variations - 1 > (u32::MAX - self.seed) as usize {
            return Err(invalid(
                "Variation seeds must fit in a 32-bit unsigned integer",
            ));
        }
        if self.variations > 1 && self.output.file_stem().is_none() {
            return Err(invalid("Provide an output filename for variations"));
        }
        if self.repeat == 0 || self.steps == 0 || !(256..=2048).contains(&self.resolution) {
            return Err(invalid(
                "Use positive steps and repeat count and a reference resolution between 256 and 2048",
            ));
        }
        if let Some((w, h)) = self.size
            && (w == 0
                || h == 0
                || w % 32 != 0
                || h % 32 != 0
                || w > 16384
                || h > 16384
                || w * h > 4_500_000)
        {
            return Err("Use multiples of 32 within the 2K pixel budget".into());
        }

        if let Some((w, h)) = self
            .size
            .or_else(|| self.images.is_empty().then_some((2048, 2048)))
        {
            self.checked_batch_size((w / 16) * (h / 16))?;
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn parse(args: &str) -> Result<Request> {
        let mut args = args.split_whitespace();
        let mut pairs = vec![("--prompt".to_owned(), "test".to_owned())];
        while let Some(k) = args.next() {
            pairs.push((k.to_owned(), args.next().unwrap_or_default().to_owned()));
        }
        Request::from_args(pairs)
    }
    #[test]
    fn official_sizes_and_ordered_references() {
        for (ratio, width, height) in [
            ("1:1", 2048, 2048),
            ("4:3", 2400, 1792),
            ("3:4", 1792, 2400),
            ("3:2", 2528, 1696),
            ("2:3", 1696, 2528),
            ("16:9", 2752, 1536),
            ("9:16", 1536, 2752),
        ] {
            for count in [0, 1, 10] {
                let mut args = format!("--ratio {ratio}");
                for i in 1..=count {
                    args.push_str(&format!(" --image {i}.png"))
                }
                let opts = parse(&args).unwrap();
                assert_eq!(opts.size, Some((width, height)));
                assert_eq!(opts.images.len(), count);
                for (i, p) in opts.images.iter().enumerate() {
                    assert_eq!(*p, PathBuf::from(format!("{}.png", i + 1)));
                }
            }
        }
    }
    #[test]
    fn optional_modes() {
        let default = parse("").unwrap();
        assert_eq!(default.cache, Reuse::Off);
        assert_eq!(default.attention, Attention::Full);
        let fast = parse("--cache taylor --attention merge").unwrap();
        assert_eq!(fast.cache, Reuse::Taylor);
        assert_eq!(fast.attention, Attention::Merge);
    }
    #[test]
    fn variation_paths_and_batch_limits() {
        let one = parse("").unwrap();
        assert_eq!((one.variations, one.batch_size), (1, 1));
        assert_eq!(one.variation_output(0), one.output);
        let job = parse("--variations 3 --batch-size 2 --output out/a.b.png").unwrap();
        assert_eq!(job.variation_output(0), PathBuf::from("out/a.b_1.png"));
        assert_eq!(job.variation_output(2), PathBuf::from("out/a.b_3.png"));
        assert_eq!(job.checked_batch_size(16384).unwrap(), 2);
        let small = parse("--variations 2 --batch-size 9 --output result").unwrap();
        assert_eq!(small.variation_output(1), PathBuf::from("result_2"));
        assert_eq!(small.checked_batch_size(16384).unwrap(), 2);
        assert!(parse("--seed 4294967294 --variations 2").is_ok());
        assert!(parse("--variations 6 --batch-size 5").is_ok());
        let edit = parse("--variations 6 --batch-size 6 --image in.png").unwrap();
        assert_eq!(edit.checked_batch_size(4096).unwrap(), 6);
        assert!(edit.checked_batch_size(16384).is_err());
    }

    #[test]
    fn reject_invalid_options() {
        for bad in [
            "--variations 0",
            "--batch-size 0",
            "--seed 4294967295 --variations 2",
            "--variations 6 --batch-size 6",
            "--size 2048x2048 --variations 6 --batch-size 6",
            "--variations 2 --output /",
            "--size 2048x2304",
            "--size 16384x16384",
            "--cache bad",
            "--attention bad",
            "--steps 0",
            "--ratio 1:2",
            "--size 512x511",
            "--size 0x512",
            "--resolution 0",
            "--ratio 3:4 --size 640x480",
            &"--image x ".repeat(11),
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }
    #[test]
    fn independent_requests() {
        let parse = Request::from_json;
        let a = parse(
            r#"{"prompt":"two","images":["a","b"],"seed":123,
            "variations":3,"batch_size":2,"cache":"taylor","attention":"merge","size":"640x384","output":"out.png"}"#,
        )
        .unwrap();
        assert_eq!(a.images.len(), 2);
        assert_eq!(a.seed, 123);
        assert_eq!((a.variations, a.batch_size), (3, 2));
        assert_eq!(a.cache, Reuse::Taylor);
        assert_eq!(a.attention, Attention::Merge);
        let b = parse(r#"{"prompt":"新","output":"b.png"}"#).unwrap();
        assert!(b.images.is_empty());
        assert_eq!(b.seed, 42);
        assert_eq!((b.variations, b.batch_size), (1, 1));
        assert_eq!(b.cache, Reuse::Off);
        assert_eq!(b.size, None);
        assert_eq!(b.attention, Attention::Full);
        for bad in [
            "bad",
            r#"{"prompt":"test","output":"a\u0000b"}"#,
            r#"{"prompt":"test","output":"a","seed":4294967296}"#,
            r#"{"prompt":"test","output":"a","steps":0}"#,
            r#"{"prompt":"test","output":"a","variations":0}"#,
            r#"{"prompt":"test","output":"a","batch_size":0}"#,
            r#"{"prompt":"test","output":"a","batch_size":1.5}"#,
            r#"{"prompt":"hi","output":"a","weights":"q8"}"#,
            r#"{"prompt":"hi","output":"a","sdpa":"metal"}"#,
            r#"{"prompt":"hi","output":"a","cache":2}"#,
            "[]",
            r#"{"prompt":"missing output"}"#,
            r#"{"prompt":"hi","output":"a","seed":true}"#,
            r#"{"prompt":"hi","output":"a","images":[{}]}"#,
            r#"{"prompt":"hi","output":"a","model":"other"}"#,
        ] {
            assert!(parse(bad).is_err());
        }
    }
}
