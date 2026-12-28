//! Unicode normalization and pattern matching via the system ICU library.
use crate::{Result, invalid};
use std::ffi::c_void;

#[link(name = "icucore")]
unsafe extern "C" {
    fn uregex_open(
        pattern: *const u16,
        length: i32,
        flags: u32,
        parse_error: *mut c_void,
        status: *mut i32,
    ) -> *mut c_void;
    fn uregex_close(regex: *mut c_void);
    fn uregex_setText(regex: *mut c_void, text: *const u16, length: i32, status: *mut i32);
    fn uregex_findNext(regex: *mut c_void, status: *mut i32) -> i8;
    fn uregex_start(regex: *mut c_void, group: i32, status: *mut i32) -> i32;
    fn uregex_end(regex: *mut c_void, group: i32, status: *mut i32) -> i32;
    fn unorm2_getNFCInstance(status: *mut i32) -> *const c_void;
    fn unorm2_normalize(
        normalizer: *const c_void,
        source: *const u16,
        length: i32,
        destination: *mut u16,
        capacity: i32,
        status: *mut i32,
    ) -> i32;
}
/// A compiled pattern. ICU retains the input until it is unbound.
pub struct Regex {
    raw: *mut c_void,
}
struct TextBinding<'a>(&'a Regex);
impl Drop for TextBinding<'_> {
    fn drop(&mut self) {
        static EMPTY: [u16; 1] = [0];
        let mut status = 0;
        unsafe {
            uregex_setText(self.0.raw, EMPTY.as_ptr(), 0, &mut status);
        }
    }
}
impl Regex {
    pub fn new(pattern: &str) -> Result<Self> {
        let pattern: Vec<_> = pattern.encode_utf16().collect();
        let mut status = 0;
        let raw = unsafe {
            uregex_open(
                pattern.as_ptr(),
                i32::try_from(pattern.len())?,
                0,
                std::ptr::null_mut(),
                &mut status,
            )
        };
        if status > 0 || raw.is_null() {
            return Err(invalid(format!(
                "ICU could not compile tokenizer regex (status {status})"
            )));
        }
        Ok(Self { raw })
    }
    /// Include unmatched substrings as separate pieces.
    pub fn split(&self, input: &str) -> Result<Vec<String>> {
        self.pieces(input, false)
    }
    /// Reject gaps and empty matches when the pattern must cover all input.
    pub fn split_exact(&self, input: &str) -> Result<Vec<String>> {
        self.pieces(input, true)
    }
    fn pieces(&self, input: &str, exact: bool) -> Result<Vec<String>> {
        let utf16: Vec<_> = input.encode_utf16().collect();
        let mut status = 0;
        unsafe {
            uregex_setText(
                self.raw,
                utf16.as_ptr(),
                i32::try_from(utf16.len())?,
                &mut status,
            );
        }
        let _binding = TextBinding(self);
        let mut result = Vec::new();
        let mut previous = 0;
        loop {
            let found = unsafe { uregex_findNext(self.raw, &mut status) };
            if status > 0 {
                return Err(invalid(format!("ICU tokenization failed ({status})")));
            }
            if found == 0 {
                break;
            }
            let start = unsafe { uregex_start(self.raw, 0, &mut status) } as usize;
            let end = unsafe { uregex_end(self.raw, 0, &mut status) } as usize;
            if status > 0 || start > end || end > utf16.len() || start < previous {
                return Err(invalid("invalid tokenizer regex range"));
            }
            if exact && (start != previous || start == end) {
                return Err(invalid("Tokenizer pattern did not cover input"));
            }
            if start > previous {
                result.push(String::from_utf16(&utf16[previous..start])?);
            }
            if end > start {
                result.push(String::from_utf16(&utf16[start..end])?);
            }
            previous = end;
        }
        if exact && previous != utf16.len() {
            return Err(invalid("Tokenizer left unmatched text"));
        }
        if previous < utf16.len() {
            result.push(String::from_utf16(&utf16[previous..])?);
        }
        Ok(result)
    }
}
impl Drop for Regex {
    fn drop(&mut self) {
        unsafe {
            uregex_close(self.raw);
        }
    }
}

pub fn normalize_nfc(text: &str) -> Result<String> {
    let source: Vec<_> = text.encode_utf16().collect();
    let mut status = 0;
    let normalizer = unsafe { unorm2_getNFCInstance(&mut status) };
    if status > 0 || normalizer.is_null() {
        return Err(invalid("ICU NFC normalizer unavailable"));
    }
    let mut destination = vec![0; source.len().saturating_mul(2).saturating_add(32)];
    let mut length = unsafe {
        unorm2_normalize(
            normalizer,
            source.as_ptr(),
            i32::try_from(source.len())?,
            destination.as_mut_ptr(),
            i32::try_from(destination.len())?,
            &mut status,
        )
    };
    if status == 15 {
        status = 0;
        destination.resize(usize::try_from(length)? + 1, 0);
        length = unsafe {
            unorm2_normalize(
                normalizer,
                source.as_ptr(),
                i32::try_from(source.len())?,
                destination.as_mut_ptr(),
                i32::try_from(destination.len())?,
                &mut status,
            )
        };
    }
    if status > 0 || length < 0 {
        return Err(invalid(format!("ICU NFC normalization failed ({status})")));
    }
    Ok(String::from_utf16(&destination[..length as usize])?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn normalizes_unicode_and_resets_between_inputs() -> Result<()> {
        assert_eq!(normalize_nfc("Cafe\u{301} 世界")?, "Café 世界");
        let re = Regex::new(r"\p{L}+")?;
        assert_eq!(re.split("Café 🚀 東京")?, ["Café", " 🚀 ", "東京"]);
        assert!(re.split_exact("two words").is_err());
        assert_eq!(re.split_exact("こんにちは")?, ["こんにちは"]);
        assert!(re.split_exact("")?.is_empty());
        assert!(Regex::new("(").is_err());
        Ok(())
    }
}
