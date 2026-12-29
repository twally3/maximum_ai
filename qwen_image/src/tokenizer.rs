use native::{
    Result,
    icu::{Regex, normalize_nfc},
    json,
};
use std::{collections::HashMap, path::Path};

pub struct Tokenizer {
    bytes: [usize; 256],
    merges: HashMap<(usize, usize), (usize, usize)>,
    regex: Regex,
    special: HashMap<String, usize>,
}
pub struct Prompt {
    pub ids: Vec<usize>,
    pub drop: usize,
    pub spans: Vec<std::ops::Range<usize>>,
}
impl Tokenizer {
    pub fn load(dir: &Path) -> Result<Self> {
        let root = json::read(dir.join("processor/tokenizer.json"))?;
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
        let bytes = std::array::from_fn(|i| {
            let code = if matches!(i,33..=126|161..=172|174..=255) {
                i
            } else {
                next += 1;
                next - 1
            };
            vocab[char::from_u32(code as u32).unwrap().to_string().as_str()]
        });
        let mut merges = HashMap::new();
        for (rank, pair) in model.get("merges")?.array()?.iter().enumerate() {
            let pair = pair.array()?;
            let (a, b) = (pair[0].string()?, pair[1].string()?);
            merges.insert(
                (vocab[a], vocab[b]),
                (rank, vocab[format!("{a}{b}").as_str()]),
            );
        }
        let special = root
            .get("added_tokens")?
            .array()?
            .iter()
            .map(|t| {
                Ok((
                    t.get("content")?.string()?.to_owned(),
                    t.get("id")?.usize()?,
                ))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            bytes,
            merges,
            regex,
            special,
        })
    }
    fn part(&self, text: &str, out: &mut Vec<usize>) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        for part in self.regex.split_exact(&normalize_nfc(text)?)? {
            let bytes = part.as_bytes();
            let mut ids: Vec<_> = bytes.iter().map(|&x| self.bytes[x as usize]).collect();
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
    pub fn encode(&self, mut text: &str) -> Result<Vec<usize>> {
        let mut out = vec![];
        while let Some((i, token, id)) = self
            .special
            .iter()
            .filter_map(|(s, &id)| text.find(s).map(|i| (i, s, id)))
            .min()
        {
            self.part(&text[..i], &mut out)?;
            out.push(id);
            text = &text[i + token.len()..];
        }
        self.part(text, &mut out)?;
        Ok(out)
    }
    pub fn prompt(&self, text: &str, grids: &[(usize, usize)]) -> Result<Prompt> {
        let mut ids = self.encode(
            "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n",
        )?;
        let drop = ids.len();
        let mut user = String::from("<|im_start|>user\n");
        let mut spans = vec![];
        for (i, &(w, h)) in grids.iter().enumerate() {
            if i > 0 {
                user.push(' ')
            }
            user.push_str(&format!("<image{}><|vision_start|>", i + 1));
            ids.extend(self.encode(&user)?);
            user.clear();
            let start = ids.len();
            ids.resize(start + w * h / 4, self.special["<|image_pad|>"]);
            spans.push(start..ids.len());
            user.push_str("<|vision_end|>");
        }
        user.push_str(if text.is_empty() { " " } else { text });
        user.push_str("<|im_end|>\n<|im_start|>assistant\n");
        ids.extend(self.encode(&user)?);
        Ok(Prompt { ids, drop, spans })
    }
}

#[test]
#[ignore = "requires the downloaded Turbo tokenizer"]
fn matches_processor() {
    let tok = Tokenizer::load(crate::releases::cached("turbo").path()).unwrap();
    let input = tok
        .prompt(
            "A red ceramic teapot on a wooden table, soft window light, photograph.",
            &[],
        )
        .unwrap();
    assert_eq!(input.drop, 14);
    assert_eq!(
        input.ids,
        [
            151644, 8948, 198, 1092, 30782, 408, 323, 23643, 279, 3897, 9934, 13, 151645, 198,
            151644, 872, 198, 32, 2518, 42024, 1013, 89901, 389, 264, 22360, 1965, 11, 8413, 3241,
            3100, 11, 10300, 13, 151645, 198, 151644, 77091, 198
        ]
    );
    let p = tok.prompt("在一起", &[(32, 16), (16, 24)]).unwrap();
    assert_eq!(p.spans.len(), 2);
    for (range, n) in p.spans.iter().zip([128, 96]) {
        assert_eq!(range.len(), n);
        assert_eq!(p.ids[range.start - 1], 151652);
        assert_eq!(p.ids[range.end], 151653);
        assert!(p.ids[range.clone()].iter().all(|&t| t == 151655));
    }
}
