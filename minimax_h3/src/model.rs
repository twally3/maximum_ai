//! Resolve only the components consumed by this job. No directory scans.
use crate::{
    Preset, Request, Spec,
    releases::{H3, PDD, TURBO},
    weights,
};
use checkpoints::{Cache, PinnedFiles};
use native::{Result, invalid};
use std::path::{Path, PathBuf};

pub struct Vae {
    pub config: PathBuf,
    pub shards: Vec<PathBuf>,
}

pub struct Model {
    pub text: Vec<PathBuf>,
    pub transformer: Vec<PathBuf>,
    pub video: Vae,
    pub audio: Vae,
    pub adapter: Option<(Spec, PathBuf)>,
}

fn shards(files: &PinnedFiles, component: &str, pack: bool) -> Result<Vec<PathBuf>> {
    let prefix = format!("{component}/");
    H3.files
        .iter()
        .map(|&(name, _)| name)
        .filter(|name| name.starts_with(&prefix) && name.ends_with(".safetensors"))
        .map(|name| {
            if pack {
                files.converted(name, "h3", weights::convert)
            } else {
                files.file(name)
            }
        })
        .collect()
}

pub fn vae(files: &PinnedFiles, component: &str) -> Result<Vae> {
    Ok(Vae {
        config: files.file(&format!("{component}/config.json"))?,
        shards: shards(files, component, false)?,
    })
}

pub fn text_encoder(files: &PinnedFiles) -> Result<Vec<PathBuf>> {
    shards(files, "text_encoder", true)
}

pub fn transformer(files: &PinnedFiles, reference: bool) -> Result<Vec<PathBuf>> {
    shards(
        files,
        if reference {
            "transformer_ref"
        } else {
            "transformer"
        },
        true,
    )
}

pub fn adapter(cache: &Cache, local: Option<&Path>, spec: Spec) -> Result<PathBuf> {
    let release = if spec.preset == Preset::Pdd {
        &PDD
    } else {
        &TURBO
    };
    let source = local.map_or_else(|| PathBuf::from(release.id), |dir| dir.join("adapters"));
    let files = cache.pinned_files(release, &source)?;
    if files.downloads_enabled() && spec.preset != Preset::Pdd {
        files.file("LICENSE")?;
    }
    files.file(spec.file)
}

pub fn resolve(r: &Request, cache: &Cache, files: &PinnedFiles) -> Result<Model> {
    let local = (r.root != Path::new(H3.id)).then_some(r.root.as_path());
    if files.downloads_enabled() {
        files.file("LICENSE")?;
        files.file("text_encoder/config.json")?;
        files.file(if r.reference {
            "transformer_ref/config.json"
        } else {
            "transformer/config.json"
        })?;
    }
    let adapter = r
        .adapter
        .map(|s| Ok::<_, native::Error>((s, adapter(cache, local, s)?)))
        .transpose()?;
    let audio = vae(files, "audio_vae")?;
    let video = vae(files, "vae")?;
    let text = text_encoder(files)?;
    let transformer = transformer(files, r.reference)?;
    Ok(Model {
        adapter,
        text,
        transformer,
        audio,
        video,
    })
}

pub fn pack(input: &Path, output: &Path) -> Result<()> {
    if output.extension().is_none_or(|ext| ext != "h3") {
        return Err(invalid("Expected OUTPUT.h3"));
    }
    let cache = Cache::workspace(true)?;
    cache.pinned_files(&H3, Path::new(H3.id))?.convert_file(
        |name| {
            name.ends_with(".safetensors")
                && (name.starts_with("transformer") || name.starts_with("text_encoder/"))
        },
        input,
        output,
        weights::convert,
    )
}

#[cfg(test)]
pub fn cached() -> PinnedFiles<'static> {
    Cache::workspace(true)
        .unwrap()
        .pinned_files(&H3, Path::new(H3.id))
        .unwrap()
}

const FIRST: &str = "transformer/diffusion_pytorch_model-00001-of-00014.safetensors";

pub fn check_adapters() -> [Spec; 3] {
    [
        Preset::Turbo4.select(false, 960 * 544),
        Preset::Turbo8.select(false, 1344 * 768),
        Preset::Pdd.select(false, 960 * 544),
    ]
}

pub fn prepare_checks(local_files_only: bool) -> Result<()> {
    let cache = Cache::workspace(local_files_only)?;
    let files = cache.pinned_files(&H3, Path::new(H3.id))?;
    files.file("LICENSE")?;
    files.file("processor/tokenizer.json")?;
    vae(&files, "audio_vae")?;
    files.converted(FIRST, "h3", weights::convert)?;
    for spec in check_adapters() {
        adapter(&cache, None, spec)?;
    }
    Ok(())
}

#[cfg(test)]
pub fn first_block() -> Result<PathBuf> {
    cached().converted(FIRST, "h3", weights::convert)
}
