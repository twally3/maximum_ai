//! Qwen's pinned pre-tokenizer, specialized to its ordered alternatives.
//! Use NFC text on Linux. Rust's Unicode predicates approximate ICU L and N.
pub fn split(mut text: &str) -> impl Iterator<Item = &str> {
    std::iter::from_fn(move || {
        let first = text.chars().next()?;
        let n = piece(text, first);
        let (part, rest) = text.split_at(n);
        text = rest;
        Some(part)
    })
}
fn piece(s: &str, first: char) -> usize {
    if first == '\'' {
        for suffix in ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"] {
            if s.get(..suffix.len())
                .is_some_and(|p| p.eq_ignore_ascii_case(suffix))
            {
                return suffix.len();
            }
        }
    }
    let letter = |c: char| c.is_alphabetic() && !c.is_numeric();
    let newline = |c: char| matches!(c, '\r' | '\n');
    let punctuation = |c: char| !c.is_whitespace() && !c.is_alphanumeric();
    if first.is_numeric() {
        return first.len_utf8();
    }
    if !newline(first) {
        let prefix = if letter(first) { 0 } else { first.len_utf8() };
        let rest = &s[prefix..];
        if rest.starts_with(letter) {
            return s.len() - rest.trim_start_matches(letter).len();
        }
    }
    let rest = s.strip_prefix(' ').unwrap_or(s);
    if rest.starts_with(punctuation) {
        return s.len()
            - rest
                .trim_start_matches(punctuation)
                .trim_start_matches(newline)
                .len();
    }
    let n = s.len() - s.trim_start().len();
    let spaces = &s[..n];
    if let Some(i) = spaces.rfind(newline) {
        return i + 1;
    }
    if n < s.len() && n > first.len_utf8() {
        return n - spaces.chars().next_back().unwrap().len_utf8();
    }
    n.max(first.len_utf8())
}

#[test]
fn qwen_boundaries() {
    assert_eq!(
        split("I'm  HERE!\n  42 世界\t").collect::<Vec<_>>(),
        [
            "I", "'m", " ", " HERE", "!\n", " ", " ", "4", "2", " 世界", "\t"
        ]
    );
}
