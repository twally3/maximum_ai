//! Streaming SHA-256 through macOS CommonCrypto.
use native::{Result, invalid};
use std::{fs::File, io::Read, path::Path};

unsafe extern "C" {
    fn CC_SHA256_Init(context: *mut u32) -> i32;
    fn CC_SHA256_Update(context: *mut u32, data: *const u8, len: u32) -> i32;
    fn CC_SHA256_Final(digest: *mut u8, context: *mut u32) -> i32;
}
pub fn sha256_file(path: impl AsRef<Path>) -> Result<String> {
    sha256_reader(File::open(path)?)
}

pub(crate) fn sha256_reader(mut file: impl Read) -> Result<String> {
    let mut context = [0u32; 28];
    if unsafe { CC_SHA256_Init(context.as_mut_ptr()) } != 1 {
        return Err(invalid("Could not initialize SHA-256"));
    }
    let mut buffer = vec![0; 1024 * 1024];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        if unsafe { CC_SHA256_Update(context.as_mut_ptr(), buffer.as_ptr(), n as u32) } != 1 {
            return Err(invalid("Could not update SHA-256"));
        }
    }
    let mut digest = [0u8; 32];
    if unsafe { CC_SHA256_Final(digest.as_mut_ptr(), context.as_mut_ptr()) } != 1 {
        return Err(invalid("Could not finalize SHA-256"));
    }
    Ok(digest.iter().map(|b| format!("{b:02x}")).collect())
}
