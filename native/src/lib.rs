pub mod checkpoint;
pub mod gguf;
pub mod json;
pub mod log_mel;
#[path = "audio/polyphase.rs"]
pub mod polyphase;
pub mod riff;
#[cfg(target_os = "macos")]
pub mod runtime;
#[cfg(target_os = "macos")]
pub mod tensor;
pub mod wav;
pub type Error = Box<dyn std::error::Error + Send + Sync>;
pub type Result<T> = std::result::Result<T, Error>;
pub fn invalid(message: impl Into<String>) -> Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, message.into()).into()
}
#[cfg(target_os = "macos")]
pub mod audio;

#[cfg(target_os = "macos")]
pub mod icu;
#[cfg(test)]
mod test_dir;
