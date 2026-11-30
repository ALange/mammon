//! Hugging Face Hub resolution: local directories or a cached download.

use anyhow::{bail, Context, Result};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

pub struct ModelDir {
    pub dir: PathBuf,
    pub weight_files: Vec<PathBuf>,
    pub chat_template_file: Option<String>,
}

fn cache_root() -> PathBuf {
    if let Ok(dir) = std::env::var("MAMMON_CACHE") {
        return PathBuf::from(dir);
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join(".cache/mammon")
}

fn token() -> Option<String> {
    for var in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Ok(t) = std::env::var(var) {
            if !t.trim().is_empty() {
                return Some(t.trim().to_string());
            }
        }
    }
    let home = std::env::var("HOME").ok()?;
    fs::read_to_string(Path::new(&home).join(".cache/huggingface/token"))
        .ok()
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty())
}

fn get(url: &str) -> Result<http::Response<ureq::Body>> {
    let mut req = ureq::get(url);
    if let Some(token) = token() {
        req = req.header("Authorization", &format!("Bearer {token}"));
    }
    req.call()
        .with_context(|| format!("requesting {url} (private model? set HF_TOKEN)"))
}

fn get_text(url: &str) -> Result<String> {
    let mut resp = get(url)?;
    Ok(resp.body_mut().read_to_string()?)
}

fn download(url: &str, dest: &Path) -> Result<()> {
    let mut resp = get(url)?;
    let mut reader = resp.body_mut().as_reader();
    let tmp = dest.with_extension("part");
    let mut file = fs::File::create(&tmp)?;
    std::io::copy(&mut reader, &mut file)?;
    file.flush()?;
    fs::rename(&tmp, dest)?;
    Ok(())
}

fn list_repo_files(repo: &str) -> Result<Vec<String>> {
    let json: serde_json::Value = serde_json::from_str(&get_text(&format!(
        "https://huggingface.co/api/models/{repo}"
    ))?)?;
    let siblings = json
        .get("siblings")
        .and_then(|s| s.as_array())
        .context("hub response without file list")?;
    Ok(siblings
        .iter()
        .filter_map(|s| {
            s.get("rfilename")
                .and_then(|f| f.as_str())
                .map(String::from)
        })
        .collect())
}

fn weight_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let index = dir.join("model.safetensors.index.json");
    if index.exists() {
        let json: serde_json::Value = serde_json::from_str(&fs::read_to_string(&index)?)?;
        let map = json
            .get("weight_map")
            .and_then(|m| m.as_object())
            .context("malformed model.safetensors.index.json")?;
        let mut names: Vec<String> = map
            .values()
            .filter_map(|v| v.as_str().map(String::from))
            .collect();
        names.sort();
        names.dedup();
        return Ok(names.into_iter().map(|n| dir.join(n)).collect());
    }
    let single = dir.join("model.safetensors");
    if single.exists() {
        return Ok(vec![single]);
    }
    let mut shards: Vec<PathBuf> = fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension().is_some_and(|e| e == "safetensors")
                && !p
                    .file_name()
                    .is_some_and(|n| n.to_string_lossy().contains("adapter"))
        })
        .collect();
    shards.sort();
    // Empty is legitimate: a quantized run reads the GGUF directly and needs no
    // safetensors. The dense path reports the problem if it does.
    Ok(shards)
}

/// Resolve `model` (a local directory or a Hub repo id) into a local directory
/// holding config, tokenizer and safetensors weights.
pub fn resolve(model: &str) -> Result<ModelDir> {
    let local = Path::new(model);
    // A path that does not exist must not be sent to the Hub as a repo id; that
    // yields a confusing 404 instead of "no such directory".
    let looks_like_path = model.starts_with('/')
        || model.starts_with("./")
        || model.starts_with("../")
        || model.ends_with(".gguf");
    if looks_like_path && !local.exists() {
        bail!("no such file or directory: {model}");
    }
    let dir = if local.join("config.json").exists() {
        local.to_path_buf()
    } else {
        let dir = cache_root().join(model.replace('/', "--"));
        fs::create_dir_all(&dir)?;
        let files = list_repo_files(model)?;
        let wanted: Vec<&String> = files
            .iter()
            .filter(|f| {
                matches!(
                    f.as_str(),
                    "config.json"
                        | "tokenizer.json"
                        | "tokenizer_config.json"
                        | "generation_config.json"
                        | "special_tokens_map.json"
                        | "chat_template.jinja"
                        | "model.safetensors"
                        | "model.safetensors.index.json"
                ) || (f.ends_with(".safetensors") && !f.contains('/'))
            })
            .collect();
        if !wanted.iter().any(|f| f.ends_with(".safetensors")) {
            bail!(
                "repository {model} has no safetensors weights at the top level; \
                 Mammon cannot read GGUF or PyTorch checkpoints"
            );
        }
        for name in wanted {
            let dest = dir.join(name);
            if dest.exists() {
                continue;
            }
            eprintln!("  downloading {name}");
            download(
                &format!("https://huggingface.co/{model}/resolve/main/{name}"),
                &dest,
            )
            .with_context(|| format!("downloading {name}"))?;
        }
        dir
    };

    for required in ["config.json", "tokenizer.json"] {
        if !dir.join(required).exists() {
            bail!("{} is missing {required}", dir.display());
        }
    }

    Ok(ModelDir {
        weight_files: weight_files(&dir)?,
        chat_template_file: dir
            .join("chat_template.jinja")
            .exists()
            .then(|| fs::read_to_string(dir.join("chat_template.jinja")).ok())
            .flatten(),
        dir,
    })
}
