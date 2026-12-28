//! Hugging Face byte-level BPE using macOS's built-in ICU regex engine.
use crate::{Result, invalid, json::Value};
use std::{collections::HashMap, path::Path};

use native::icu::{Regex, normalize_nfc};
pub struct Tokenizer {
    vocab: HashMap<String, usize>,
    ranks: HashMap<(String, String), usize>,
    special: Vec<(String, usize)>,
    byte_chars: [char; 256],
    regex: Regex,
}
impl Tokenizer {
    pub fn from_directory(directory: impl AsRef<Path>) -> Result<Self> {
        let directory = directory.as_ref();
        let consolidated = directory.join("tokenizer.json");
        if consolidated.exists() {
            return Self::load(consolidated);
        }
        Self::from_split_files(directory)
    }
    // The pinned text resources must take precedence over any extra tokenizer.json.
    pub(crate) fn from_split_files(directory: &Path) -> Result<Self> {
        let config = crate::json::read(directory.join("tokenizer_config.json"))?;
        if config.get("tokenizer_class")?.string()? != "Qwen2Tokenizer" {
            return Err(invalid("unsupported text tokenizer class"));
        }
        let vocab = crate::json::read(directory.join("vocab.json"))?;
        let vocab = vocab
            .object()?
            .iter()
            .map(|(k, v)| Ok((k.clone(), v.usize()?)))
            .collect::<Result<HashMap<_, _>>>()?;
        let mut ranks = HashMap::new();
        for line in std::fs::read_to_string(directory.join("merges.txt"))?
            .lines()
            .filter(|s| !s.starts_with('#') && !s.is_empty())
        {
            let (a, b) = line
                .split_once(' ')
                .ok_or_else(|| invalid("invalid BPE merge"))?;
            ranks.insert((a.to_owned(), b.to_owned()), ranks.len());
        }
        let mut special = Vec::new();
        for (id, token) in config.get("added_tokens_decoder")?.object()? {
            special.push((token.get("content")?.string()?.to_owned(), id.parse()?));
        }
        special.sort_by_key(|v| std::cmp::Reverse(v.0.len()));
        let mut byte_chars = ['\0'; 256];
        let mut extra = 256;
        for (byte, ch) in byte_chars.iter_mut().enumerate() {
            let cp = if (33..=126).contains(&byte)
                || (161..=172).contains(&byte)
                || (174..=255).contains(&byte)
            {
                byte as u32
            } else {
                let cp = extra;
                extra += 1;
                cp
            };
            *ch = char::from_u32(cp).unwrap();
        }
        let pattern = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        Ok(Self {
            vocab,
            ranks,
            special,
            byte_chars,
            regex: Regex::new(pattern)?,
        })
    }
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let json = crate::json::read(path)?;
        let model = json.get("model")?;
        if model.get("type")?.string()? != "BPE" {
            return Err(invalid("only Qwen byte-level BPE is supported"));
        }
        let vocab = model
            .get("vocab")?
            .object()?
            .iter()
            .map(|(k, v)| Ok((k.clone(), v.usize()?)))
            .collect::<Result<HashMap<_, _>>>()?;
        let mut ranks = HashMap::new();
        for (rank, merge) in model.get("merges")?.array()?.iter().enumerate() {
            let (a, b) = match merge {
                Value::String(s) => {
                    let (a, b) = s
                        .split_once(' ')
                        .ok_or_else(|| invalid("invalid BPE merge"))?;
                    (a.to_owned(), b.to_owned())
                }
                Value::Array(v) if v.len() == 2 => {
                    (v[0].string()?.to_owned(), v[1].string()?.to_owned())
                }
                _ => return Err(invalid("invalid BPE merge")),
            };
            ranks.insert((a, b), rank);
        }
        let mut special = Vec::new();
        for token in json.get("added_tokens")?.array()? {
            special.push((
                token.get("content")?.string()?.to_owned(),
                token.get("id")?.usize()?,
            ));
        }
        special.sort_by_key(|v| std::cmp::Reverse(v.0.len()));
        let mut byte_chars = ['\0'; 256];
        let mut extra = 256;
        for (byte, ch) in byte_chars.iter_mut().enumerate() {
            let cp = if (33..=126).contains(&byte)
                || (161..=172).contains(&byte)
                || (174..=255).contains(&byte)
            {
                byte as u32
            } else {
                let cp = extra;
                extra += 1;
                cp
            };
            *ch = char::from_u32(cp).unwrap();
        }
        fn pattern(value: &Value) -> Option<&str> {
            if let Some(p) = value
                .optional("pattern")
                .and_then(|p| p.optional("Regex"))
                .and_then(|p| p.string().ok())
            {
                return Some(p);
            }
            value
                .optional("pretokenizers")?
                .array()
                .ok()?
                .iter()
                .find_map(pattern)
        }
        let pattern = pattern(json.get("pre_tokenizer")?)
            .ok_or_else(|| invalid("tokenizer has no regex pre-tokenizer"))?;
        Ok(Self {
            vocab,
            ranks,
            special,
            byte_chars,
            regex: Regex::new(pattern)?,
        })
    }
    pub fn encode(&self, text: &str) -> Result<Vec<usize>> {
        let mut output = Vec::new();
        let mut remaining = text;
        while !remaining.is_empty() {
            let next = self
                .special
                .iter()
                .filter_map(|(s, id)| remaining.find(s).map(|index| (index, s, *id)))
                .min_by_key(|(index, s, _)| (*index, usize::MAX - s.len()));
            if let Some((index, token, id)) = next {
                self.ordinary(&remaining[..index], &mut output)?;
                output.push(id);
                remaining = &remaining[index + token.len()..];
            } else {
                self.ordinary(remaining, &mut output)?;
                break;
            }
        }
        Ok(output)
    }
    fn ordinary(&self, text: &str, output: &mut Vec<usize>) -> Result<()> {
        let text = normalize_nfc(text)?;
        for piece in self.regex.split(&text)? {
            let mut parts: Vec<String> = piece
                .bytes()
                .map(|b| self.byte_chars[b as usize].to_string())
                .collect();
            while parts.len() > 1 {
                let best = parts
                    .windows(2)
                    .enumerate()
                    .filter_map(|(i, p)| {
                        self.ranks
                            .get(&(p[0].clone(), p[1].clone()))
                            .map(|rank| (*rank, i))
                    })
                    .min();
                let Some((_, index)) = best else {
                    break;
                };
                let right = parts.remove(index + 1);
                parts[index].push_str(&right);
            }
            for part in parts {
                output.push(
                    *self
                        .vocab
                        .get(&part)
                        .ok_or_else(|| invalid(format!("BPE vocabulary lacks {part:?}")))?,
                );
            }
        }
        Ok(())
    }
}
