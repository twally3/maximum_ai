use checkpoints::{Cache, Spec};
use native::{Result, invalid};
use std::path::{Path, PathBuf};

pub const BREEZE: Spec = Spec {
    id: "BreezeBlue/Breeze-TTS-2",
    revision: "3e28c5151381a722f1d8661b4118c298caa77aa4",
    files: &[
        (
            "LICENSE",
            "f158b88cd51473925e1ce8c39f4c7c9e419304ad71371896c4ff18fa1351dca2",
        ),
        (
            "audio_tokenizer/config.json",
            "ee65bb901c876664ab8707c487157aa1a6ee57c65969b28fb5ec9dc211e68167",
        ),
        (
            "audio_tokenizer/model.safetensors",
            "836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258",
        ),
        (
            "audio_tokenizer/preprocessor_config.json",
            "fcb3805e597e786d4067706e602f6688524640f8d3396790e2e09b5942fcbdfb",
        ),
        (
            "config.json",
            "57849eb756ca1602efe89afcc5c70379dd127f8deeb9f655204d4340190ea929",
        ),
        (
            "generation_config.json",
            "2ef3f2c0ab8d9ad241059138a795433c5410fd9954efb9625674ecd2a9529434",
        ),
        (
            "model-00001-of-00002.safetensors",
            "abf813781256e10cbe81f2dbb415f897556225d4dfa0282d67aa8ea164e114a9",
        ),
        (
            "model-00002-of-00002.safetensors",
            "36aa73b1a11361e1774db90d9c63c63303b294c022de112aa51904d940edcef1",
        ),
        (
            "model.safetensors.index.json",
            "19977e3d96bb502ed3165b48adff094f6bd71ec3d349940d1a3ba6a0060bd5e3",
        ),
        (
            "special_tokens_map.json",
            "194f265bb588d142a16f27d9576104eb3dab3d7ba9961541d2d6e3d5e77e6470",
        ),
        (
            "tokenizer.json",
            "d3ec9ac3eb2392389b9f5112e85d8b43316494addb587ba7b7a9d61eac23af96",
        ),
        (
            "tokenizer_config.json",
            "2c084fd6725c2284e8aa6da095a8d036d48fe79665595bfcd50371821b620e44",
        ),
    ],
    optional: &[],
};
pub fn resolve(model: &Path, revision: Option<&str>, offline: bool) -> Result<PathBuf> {
    if revision.is_some_and(|r| r != BREEZE.revision) {
        return Err(invalid("expected pinned Breeze revision"));
    }
    let source = if model
        .to_str()
        .is_some_and(|m| m.eq_ignore_ascii_case(BREEZE.id))
    {
        Path::new(BREEZE.id)
    } else {
        model
    };
    let cache = Cache::workspace(offline)?;
    let files = cache.pinned_files(&BREEZE, source)?;
    let config = files.file("config.json")?;
    for &(name, _) in BREEZE.files {
        if name != "config.json" {
            files.file(name)?;
        }
    }
    Ok(config.parent().unwrap().to_owned())
}

// compute_model_digest in breeze_infer/api.py over the pinned config, index
// and both shards. Valid only after every release pin has been checked.
pub const MODEL_DIGEST: &str = "dd53c513728ad562e40fb228334536fc91bed96dc3fb2cf64edb600908276794";
