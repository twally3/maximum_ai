#[cfg(h3_metal)]
use native::icu::{Regex, normalize_nfc};
#[cfg(h3_cuda)]
#[path = "cuda/pieces.rs"]
mod pieces;
use std::{collections::HashMap, path::Path};

pub struct Tokenizer {
    bytes: [usize; 256],
    merges: HashMap<(usize, usize), (usize, usize)>,
    #[cfg(h3_metal)]
    regex: Regex,
    special: HashMap<String, usize>,
}
pub struct Prompt {
    pub ids: Vec<usize>,

    pub spans: Vec<std::ops::Range<usize>>,
}
impl Tokenizer {
    pub fn load(file: &Path) -> native::Result<Self> {
        let root = native::json::read(file)?;
        #[cfg(h3_metal)]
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
            .collect::<native::Result<HashMap<_, _>>>()?;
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
        for (rank, m) in model.get("merges")?.array()?.iter().enumerate() {
            let (a, b) = m.string()?.split_once(' ').unwrap();
            merges.insert(
                (vocab[a], vocab[b]),
                (rank, vocab[format!("{a}{b}").as_str()]),
            );
        }
        let mut special = HashMap::new();
        for t in root.get("added_tokens")?.array()? {
            special.insert(
                t.get("content")?.string()?.to_owned(),
                t.get("id")?.usize()?,
            );
        }
        Ok(Self {
            bytes,
            merges,
            #[cfg(h3_metal)]
            regex,
            special,
        })
    }
    fn part(&self, text: &str, out: &mut Vec<usize>) {
        #[cfg(h3_metal)]
        let pieces = self
            .regex
            .split_exact(&normalize_nfc(text).unwrap())
            .unwrap();
        #[cfg(h3_cuda)]
        let pieces = pieces::split(text);
        for piece in pieces {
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
    }
    pub fn encode(&self, mut text: &str) -> Vec<usize> {
        let mut out = vec![];
        while let Some((i, token, id)) = self
            .special
            .iter()
            .filter_map(|(s, &id)| text.find(s).map(|i| (i, s, id)))
            .min()
        {
            self.part(&text[..i], &mut out);
            out.push(id);
            text = &text[i + token.len()..];
        }
        self.part(text, &mut out);
        out
    }
}

use crate::{dit::Kind, image::Image, media::Reference};
pub fn presentation<'a>(
    tok: &Tokenizer,
    text: &str,
    refs: &'a [Reference],
) -> (Prompt, Vec<usize>, Vec<[&'a Image; 2]>) {
    let mut p = Prompt {
        ids: vec![],
        spans: vec![],
    };
    let mut images = vec![];
    let (mut sound, mut picture, mut video) = (0, 0, 0);
    for r in refs {
        if !r.audio.is_empty() {
            sound += 1;
            p.ids.extend(tok.encode(&format!("<Audio {sound}>: ")));
        }
        if r.kind == Kind::Audio {
            continue;
        }
        let movie = r.kind == Kind::Video;
        let label = if movie {
            video += 1;
            format!("<Video {video}>: ")
        } else {
            picture += 1;
            format!("<Picture {picture}>: ")
        };
        p.ids.extend(tok.encode(&label));
        let frames: Vec<_> = r.frames.iter().step_by(12).collect();
        for (i, pair) in frames.chunks(2).enumerate() {
            if movie {
                let seconds = i as f64 + if pair.len() == 2 { 0.25 } else { 0. };
                p.ids.extend(tok.encode(&format!("<{seconds:.1} seconds>")));
            }
            p.ids.push(tok.special["<|vision_start|>"]);
            let start = p.ids.len();
            let n = pair[0].w * pair[0].h / 1024;
            let pad = if movie {
                "<|video_pad|>"
            } else {
                "<|image_pad|>"
            };
            p.ids.resize(start + n, tok.special[pad]);
            p.spans.push(start..start + n);
            p.ids.push(tok.special["<|vision_end|>"]);
            images.push([pair[0], *pair.last().unwrap()]);
        }
    }
    p.ids.extend(tok.encode(text));
    let mut tags = vec![1; p.ids.len()];
    for s in &p.spans {
        tags[s.start - 1..=s.end].fill(0);
    }
    (p, tags, images)
}

#[test]
#[ignore = "requires H3 tokenizer"]
fn raw_prompt() {
    let tok = Tokenizer::load(
        &crate::model::cached()
            .file("processor/tokenizer.json")
            .unwrap(),
    )
    .unwrap();
    let (p, tags, _) = presentation(
        &tok,
        "A red ceramic teapot on a wooden table, soft window light, photograph.",
        &[],
    );
    assert_eq!(
        p.ids,
        [
            32, 2518, 42024, 1013, 89901, 389, 264, 22360, 1965, 11, 8413, 3241, 3100, 11, 10300,
            13
        ]
    );
    assert_eq!(tags, vec![1; 16]);
    let refs = [Reference {
        kind: Kind::Image,
        frames: vec![Image {
            w: 64,
            h: 96,
            pixels: vec![],
        }],
        audio: vec![],
    }];
    let (p, tags, _) = presentation(&tok, "在一起", &refs);
    let s = &p.spans[0];
    assert_eq!(p.ids[s.clone()], [151655; 6]);
    assert_eq!(tags[s.start - 1..=s.end], [0; 8]);
}
