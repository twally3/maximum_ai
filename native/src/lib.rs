pub mod checkpoint;
pub mod gguf;
pub mod json;
pub mod log_mel;
pub mod runtime;
pub mod tensor;
pub mod wav;
pub type Error = Box<dyn std::error::Error + Send + Sync>;
pub type Result<T> = std::result::Result<T, Error>;
pub fn invalid(message: impl Into<String>) -> Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, message.into()).into()
}
pub mod audio;

pub mod icu;
#[cfg(test)]
mod test_dir;
