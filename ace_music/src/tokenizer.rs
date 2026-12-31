use native::{
    Result,
    icu::{Regex, normalize_nfc},
    invalid, json,
};
use std::{collections::HashMap, path::Path};

// Flash's two vocabularies have different regexes and merge serializations.
// Decode concatenated bytes, since UTF-8 sequences can straddle tokens.
pub struct Tokenizer {
    bytes: [usize; 256],
    regex: Regex,
    merges: HashMap<(usize, usize), (usize, usize)>,
    special: HashMap<String, usize>,
    pieces: Vec<Vec<u8>>,
}
impl Tokenizer {
    pub fn load(path: &Path) -> Result<Self> {
        let root = json::read(path)?;
        let regex = Regex::new(
            root.get("pre_tokenizer")?.get("pretokenizers")?.array()?[0]
                .get("pattern")?
                .get("Regex")?
                .string()?,
        )?;
        let model = root.get("model")?;
        let vocab = model
            .get("vocab")?
            .object()?
            .iter()
            .map(|(k, v)| Ok((k.as_str(), v.usize()?)))
            .collect::<Result<HashMap<_, _>>>()?;
        let mut next = 256;
        let mut reverse = HashMap::new();
        let bytes = std::array::from_fn(|i| {
            let code = if matches!(i,33..=126|161..=172|174..=255) {
                i
            } else {
                next += 1;
                next - 1
            };
            let c = char::from_u32(code as u32).unwrap();
            reverse.insert(c, i as u8);
            vocab[c.to_string().as_str()]
        });
        let mut pieces = vec![Vec::new(); 280845];
        for (&s, &id) in &vocab {
            pieces[id] = s.chars().map(|c| reverse[&c]).collect();
        }
        let mut merges = HashMap::new();
        for (rank, m) in model.get("merges")?.array()?.iter().enumerate() {
            let (a, b) = match m {
                json::Value::Array(v) if v.len() == 2 => (v[0].string()?, v[1].string()?),
                _ => m
                    .string()?
                    .split_once(' ')
                    .ok_or_else(|| invalid("Invalid merge"))?,
            };
            merges.insert(
                (vocab[a], vocab[b]),
                (rank, vocab[format!("{a}{b}").as_str()]),
            );
        }
        let mut special = HashMap::new();
        for t in root.get("added_tokens")?.array()? {
            let s = t.get("content")?.string()?;
            let id = t.get("id")?.usize()?;
            pieces[id] = s.as_bytes().to_vec();
            special.insert(s.to_string(), id);
        }
        Ok(Self {
            bytes,
            regex,
            merges,
            special,
            pieces,
        })
    }
    fn part(&self, text: &str, out: &mut Vec<usize>) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        for piece in self.regex.split_exact(&normalize_nfc(text)?)? {
            let mut ids: Vec<_> = piece.bytes().map(|x| self.bytes[x as usize]).collect();
            while let Some((_, i, id)) = ids
                .windows(2)
                .enumerate()
                .filter_map(|(i, p)| {
                    self.merges
                        .get(&(p[0], p[1]))
                        .map(|&(rank, id)| (rank, i, id))
                })
                .min()
            {
                ids[i] = id;
                ids.remove(i + 1);
            }
            out.extend(ids);
        }
        Ok(())
    }
    pub fn encode(&self, text: &str) -> Result<Vec<usize>> {
        let mut out = vec![];
        let mut start = 0;
        for (i, _) in text.match_indices('<') {
            if i < start {
                continue;
            }
            if let Some(len) = text[i..].find('>').filter(|&l| l < 64)
                && let Some(&id) = self.special.get(&text[i..=i + len])
            {
                self.part(&text[start..i], &mut out)?;
                out.push(id);
                start = i + len + 1;
            }
        }
        self.part(&text[start..], &mut out)?;
        Ok(out)
    }
    pub fn decode(&self, ids: &[usize]) -> String {
        let bytes: Vec<u8> = ids
            .iter()
            .flat_map(|&i| self.pieces[i].iter().copied())
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}
