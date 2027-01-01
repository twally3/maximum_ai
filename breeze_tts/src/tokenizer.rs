//! Gemma BPE with leftmost rank ties, added tokens and UTF-8 byte fallback.
use native::{Result, invalid, json};
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    path::Path,
};

pub struct Tokenizer {
    vocab: HashMap<String, usize>,
    added: HashMap<char, Vec<(String, usize)>>,
    merges: HashMap<(usize, usize), (usize, usize)>,
}
impl Tokenizer {
    pub(crate) fn load(path: &Path) -> Result<Self> {
        let root = json::read(path)?;
        let model = root.get("model")?;
        let vocab = model
            .get("vocab")?
            .object()?
            .iter()
            .map(|(name, id)| Ok((name.clone(), id.usize()?)))
            .collect::<Result<HashMap<_, _>>>()?;
        let mut added = HashMap::<_, Vec<_>>::new();
        for item in root.get("added_tokens")?.array()? {
            let s = item.get("content")?.string()?;
            added
                .entry(
                    s.chars()
                        .next()
                        .ok_or_else(|| invalid("empty added token"))?,
                )
                .or_default()
                .push((s.to_owned(), item.get("id")?.usize()?));
        }
        for list in added.values_mut() {
            list.sort_unstable_by_key(|(s, _)| Reverse(s.len()));
        }
        let mut merges = HashMap::new();
        for (rank, entry) in model.get("merges")?.array()?.iter().enumerate() {
            let [a, b] = entry.array()? else {
                return Err(invalid("invalid BPE pair"));
            };
            let (a, b) = (a.string()?, b.string()?);
            let id = |s: &str| {
                vocab
                    .get(s)
                    .copied()
                    .ok_or_else(|| invalid(format!("missing BPE piece {s:?}")))
            };
            merges.insert((id(a)?, id(b)?), (rank, id(&format!("{a}{b}"))?));
        }
        Ok(Self {
            vocab,
            added,
            merges,
        })
    }

    /// Encode one independent text segment including its leading BOS.
    pub fn encode(&self, mut text: &str) -> Result<Vec<usize>> {
        let mut result = vec![2];
        let mut ids = vec![];
        while let Some(c) = text.chars().next() {
            if let Some((piece, id)) = self
                .added
                .get(&c)
                .and_then(|items| items.iter().find(|(s, _)| text.starts_with(s)))
            {
                self.merge(&mut ids, &mut result);
                result.push(*id);
                text = &text[piece.len()..];
                continue;
            }
            let mut buf = [0; 4];
            let s = if c == ' ' {
                "▁"
            } else {
                c.encode_utf8(&mut buf)
            };
            if let Some(id) = self.vocab.get(s) {
                ids.push(*id)
            } else {
                for byte in s.bytes() {
                    ids.push(
                        *self
                            .vocab
                            .get(&format!("<0x{byte:02X}>"))
                            .ok_or_else(|| invalid("missing fallback byte"))?,
                    );
                }
            }
            text = &text[c.len_utf8()..];
        }
        self.merge(&mut ids, &mut result);
        Ok(result)
    }

    fn merge(&self, ids: &mut Vec<usize>, out: &mut Vec<usize>) {
        let n = ids.len();
        if n == 0 {
            return;
        }
        let mut prev: Vec<_> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut next: Vec<_> = (1..=n).collect();
        let mut heap = BinaryHeap::new();
        let enqueue = |heap: &mut BinaryHeap<_>, ids: &[usize], i: usize, j: usize| {
            if i < n
                && j < n
                && let Some(&(rank, merged)) = self.merges.get(&(ids[i], ids[j]))
            {
                heap.push(Reverse((rank, i, j, merged)));
            }
        };
        for i in 1..n {
            enqueue(&mut heap, ids, i - 1, i);
        }
        while let Some(Reverse((rank, i, j, merged))) = heap.pop() {
            if next[i] != j || self.merges.get(&(ids[i], ids[j])) != Some(&(rank, merged)) {
                continue;
            }
            ids[i] = merged;
            next[i] = next[j];
            next[j] = n;
            if next[i] < n {
                prev[next[i]] = i;
            }
            enqueue(&mut heap, ids, prev[i], i);
            enqueue(&mut heap, ids, i, next[i]);
        }
        let mut i = 0;
        while i < n {
            out.push(ids[i]);
            i = next[i];
        }
        ids.clear();
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rank_ties_and_invalidated_neighbors() {
        let t = Tokenizer {
            vocab: HashMap::new(),
            added: HashMap::new(),
            merges: HashMap::from([((1, 1), (0, 2)), ((2, 1), (1, 3)), ((2, 2), (2, 4))]),
        };
        let mut out = vec![];
        t.merge(&mut vec![1, 1, 1, 1], &mut out);
        assert_eq!(out, [4]);
        t.merge(&mut vec![1, 1, 1], &mut out);
        assert_eq!(out, [4, 3]);
    }
}
