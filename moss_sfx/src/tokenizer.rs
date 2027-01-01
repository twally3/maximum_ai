use native::{
    Result,
    icu::{Regex, normalize_nfc},
    invalid, json,
};
use std::collections::HashMap;

pub struct Tokenizer {
    bytes: [usize; 256],
    regex: Regex,
    merges: HashMap<(usize, usize), (usize, usize)>,
    special: HashMap<String, usize>,
}
impl Tokenizer {
    pub fn load(text: &str) -> Result<Self> {
        let root = json::parse(text)?;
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
            let c = char::from_u32(code as u32).unwrap();

            vocab[c.to_string().as_str()]
        });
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

            special.insert(s.to_string(), id);
        }
        Ok(Self {
            bytes,
            regex,
            merges,
            special,
        })
    }
    fn part(&self, text: &str, out: &mut Vec<usize>) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        for piece in self.regex.split_exact(text)? {
            if out.len() >= 512 {
                break;
            }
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
        let cleaned = clean(text)?;
        let text = cleaned.as_str();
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
        out.truncate(512);
        Ok(out)
    }
}
fn entity(code: &str) -> Option<char> {
    if let Some(n) = code.strip_prefix('#') {
        let v = if let Some(h) = n.strip_prefix(['x', 'X']) {
            u32::from_str_radix(h, 16).ok()?
        } else {
            n.parse().ok()?
        };
        return char::from_u32(v);
    }
    Some(match code {
        "lt" | "LT" => '<',
        "gt" | "GT" => '>',
        "amp" | "AMP" => '&',
        "quot" | "QUOT" => '"',
        "apos" => '\'',
        "nbsp" => ' ',
        "ndash" => '–',
        "mdash" => '—',
        "hellip" => '…',
        "lsquo" | "rsquo" => '\'',
        "ldquo" | "rdquo" => '"',
        "copy" => '©',
        _ => return None,
    })
}
fn clean(text: &str) -> Result<String> {
    let mut s = text.to_string();
    for _ in 0..8 {
        if !s.contains('&') {
            break;
        }
        let mut out = String::new();
        let mut last = 0;
        for (i, _) in s.match_indices('&') {
            if let Some(end) = s[i..].bytes().take(34).position(|v| v == b';')
                && let Some(c) = entity(&s[i + 1..i + end])
            {
                out.push_str(&s[last..i]);
                out.push(c);
                last = i + end + 1;
            }
        }
        if last == 0 {
            break;
        }
        out.push_str(&s[last..]);
        s = out;
    }
    let mut out = String::new();
    for c in s.chars() {
        match c {
            '！'..='～' => out.push(char::from_u32(c as u32 - 0xfee0).unwrap()),
            '‘'..='‛' | 'ʼ' => out.push('\''),
            '“'..='‟' => out.push('"'),
            'ﬀ' => out.push_str("ff"),
            'ﬁ' => out.push_str("fi"),
            'ﬂ' => out.push_str("fl"),
            'ﬃ' => out.push_str("ffi"),
            'ﬄ' => out.push_str("ffl"),
            'ﬅ' | 'ﬆ' => out.push_str("st"),
            '\u{feff}' | '\u{206a}'..='\u{206f}' => (),
            _ if c.is_control() && !c.is_whitespace() => (),
            _ => out.push(c),
        }
    }
    normalize_nfc(&out.split_whitespace().collect::<Vec<_>>().join(" "))
}
#[test]
fn cleaning() {
    assert_eq!(
        clean("  Ａ\u{a0}“ﬁre” &amp;amp; &#x1f514; cafe\u{301}\n").unwrap(),
        "A \"fire\" & 🔔 café"
    );
}
