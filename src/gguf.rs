//! GGUF import: dequantize a llama.cpp checkpoint into a safetensors model that
//! the rest of Mammon can load, ablate and export.
//!
//! Quantization formats (Q4_0 … Q6_K, F16/BF16) are dequantized by candle; the
//! output is written as bf16 weights with f32 norms.

use anyhow::{bail, Context, Result};
use candle_core::quantized::gguf_file::{Content, Value};
use candle_core::{DType, Device, Tensor};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

fn get<'a>(m: &'a HashMap<String, Value>, key: &str) -> Option<&'a Value> {
    m.get(key)
}

fn as_f64(v: &Value) -> Option<f64> {
    match v {
        Value::F32(x) => Some(*x as f64),
        Value::F64(x) => Some(*x),
        Value::U8(x) => Some(*x as f64),
        Value::I8(x) => Some(*x as f64),
        Value::U16(x) => Some(*x as f64),
        Value::I16(x) => Some(*x as f64),
        Value::U32(x) => Some(*x as f64),
        Value::I32(x) => Some(*x as f64),
        Value::U64(x) => Some(*x as f64),
        Value::I64(x) => Some(*x as f64),
        _ => None,
    }
}

fn as_str(v: &Value) -> Option<&str> {
    match v {
        Value::String(s) => Some(s),
        _ => None,
    }
}

/// Scalars are sometimes stored per-layer as arrays; use the first entry.
fn scalar(m: &HashMap<String, Value>, key: &str) -> Option<f64> {
    match get(m, key)? {
        Value::Array(items) => items.first().and_then(as_f64),
        v => as_f64(v),
    }
}

fn string(m: &HashMap<String, Value>, key: &str) -> Option<String> {
    get(m, key).and_then(as_str).map(String::from)
}

fn strings(m: &HashMap<String, Value>, key: &str) -> Vec<String> {
    match get(m, key) {
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|v| as_str(v).map(String::from))
            .collect(),
        _ => Vec::new(),
    }
}

fn floats(m: &HashMap<String, Value>, key: &str) -> Vec<f32> {
    match get(m, key) {
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|v| as_f64(v).map(|x| x as f32))
            .collect(),
        _ => Vec::new(),
    }
}

fn ints(m: &HashMap<String, Value>, key: &str) -> Vec<u64> {
    match get(m, key) {
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|v| as_f64(v).map(|x| x as u64))
            .collect(),
        _ => Vec::new(),
    }
}

fn unk_id(m: &HashMap<String, Value>, tokens: &[String]) -> Option<usize> {
    scalar(m, "tokenizer.ggml.unknown_token_id")
        .map(|v| v as usize)
        .or_else(|| tokens.iter().position(|t| t == "<unk>"))
        // llama.cpp defaults the unknown token to id 0 when unset.
        .or(Some(0))
}

/// Tokens marked as control/user-defined in the GGUF, which must not be split.
fn special_tokens(meta: &HashMap<String, Value>, tokens: &[String]) -> Vec<String> {
    match get(meta, "tokenizer.ggml.token_type") {
        Some(Value::Array(types)) => tokens
            .iter()
            .zip(types)
            .filter(|(name, t)| {
                let kind = as_f64(t).unwrap_or(1.0);
                (kind == 3.0 || kind == 4.0) && (name.starts_with('<') || name.starts_with('['))
            })
            .map(|(name, _)| name.clone())
            .collect(),
        _ => Vec::new(),
    }
}

fn with_specials(
    mut tok: tokenizers::Tokenizer,
    specials: &[String],
) -> Result<tokenizers::Tokenizer> {
    if !specials.is_empty() {
        let added: Vec<tokenizers::AddedToken> = specials
            .iter()
            .map(|s| tokenizers::AddedToken::from(s.clone(), true))
            .collect();
        tok.add_special_tokens(added)
            .map_err(|e| anyhow::anyhow!("registering special tokens: {e}"))?;
    }
    Ok(tok)
}

/// GPT-2 / BPE vocabulary as stored by llama.cpp.
fn bpe_tokenizer(
    tokens: &[String],
    merges: &[(String, String)],
    specials: &[String],
) -> Result<tokenizers::Tokenizer> {
    use tokenizers::models::bpe::BPE;
    use tokenizers::pre_tokenizers::byte_level::ByteLevel;

    let vocab: tokenizers::models::bpe::Vocab = tokens
        .iter()
        .enumerate()
        .map(|(i, t)| (t.clone(), i as u32))
        .collect();
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, merges.to_vec())
        .build()
        .map_err(|e| anyhow::anyhow!("building BPE tokenizer from GGUF: {e}"))?;
    let mut tok = tokenizers::Tokenizer::new(bpe);
    // llama.cpp tokenizes without a leading space (GPT-2's default adds one)
    // and uses the GPT-2 regex for pre-splitting.
    tok.with_pre_tokenizer(Some(ByteLevel::new(false, true, true)));
    tok.with_decoder(Some(ByteLevel::default()));
    with_specials(tok, specials)
}

/// SentencePiece vocabulary (llama/mistral style): tokens carry `▁` for spaces
/// and a per-token score that the segmenter uses.
fn spm_tokenizer(
    tokens: &[String],
    scores: &[f32],
    unk: Option<usize>,
    specials: &[String],
) -> Result<tokenizers::Tokenizer> {
    use tokenizers::models::unigram::Unigram;
    use tokenizers::pre_tokenizers::metaspace::{Metaspace, PrependScheme};

    if scores.len() != tokens.len() {
        bail!(
            "SentencePiece vocabulary has {scores} scores for {} tokens; \
             pass --tokenizer <tokenizer.json> instead",
            tokens.len(),
            scores = scores.len()
        );
    }
    let byte_fallback = tokens
        .iter()
        .any(|t| t.starts_with("<0x") && t.ends_with('>') && t.len() == 6);
    let vocab: Vec<(String, f64)> = tokens
        .iter()
        .cloned()
        .zip(scores.iter().map(|s| *s as f64))
        .collect();
    let unigram = Unigram::from(vocab, unk, byte_fallback)
        .map_err(|e| anyhow::anyhow!("building SentencePiece vocabulary: {e}"))?;
    let mut tok = tokenizers::Tokenizer::new(unigram);
    // `First`, not `Always`: HF's SPM tokenizers prepend the space marker once at
    // the start, so text following a special token does not gain a leading ▁.
    tok.with_pre_tokenizer(Some(Metaspace::new('▁', PrependScheme::First, true)));
    tok.with_decoder(Some(Metaspace::new('▁', PrependScheme::Never, true)));
    with_specials(tok, specials)
}

/// BPE merges are `"a b"` strings in llama.cpp GGUFs; some writers store the
/// pair as token ids instead, so accept both forms.
fn merge_pairs(m: &HashMap<String, Value>, tokens: &[String]) -> Vec<(String, String)> {
    let by_id = |v: &Value| -> Option<String> {
        match v {
            Value::String(s) => Some(s.clone()),
            Value::U32(i) => tokens.get(*i as usize).cloned(),
            Value::I32(i) if *i >= 0 => tokens.get(*i as usize).cloned(),
            _ => None,
        }
    };
    match get(m, "tokenizer.ggml.merges") {
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|v| match v {
                Value::String(s) => {
                    let (a, b) = s.split_once(' ')?;
                    Some((a.to_string(), b.to_string()))
                }
                Value::Array(pair) if pair.len() == 2 => Some((by_id(&pair[0])?, by_id(&pair[1])?)),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn cache_dir(path: &Path) -> Result<PathBuf> {
    let root = match std::env::var("MAMMON_CACHE") {
        Ok(dir) => PathBuf::from(dir),
        Err(_) => PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into()))
            .join(".cache/mammon"),
    };
    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "gguf".into());
    let size = fs::metadata(path)?.len();
    // Size alone is not a safe cache key: two quantizations of the same model can
    // have identical byte counts (imatrix changes values, not block layout).
    let mtime = fs::metadata(path)?
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);
    Ok(root.join(format!("gguf-{stem}-{size}-{mtime}")))
}

// GGUF tensor name -> Hugging Face name. `None` for tensors Mammon does not use.

/// A GGUF file, or the set of shards a split checkpoint is distributed across.
///
/// llama.cpp writes `name-00001-of-00003.gguf`, ... where **each shard has its own
/// header**: its own tensor list and its own data offset. Metadata is usually
/// repeated, but only the shard that carries it is authoritative.
pub(crate) struct Shards {
    pub files: Vec<std::fs::File>,
    pub contents: Vec<Content>,
    /// Index of the shard holding the authoritative metadata.
    meta_index: usize,
}

/// Expand `...-00002-of-00003.gguf` to every sibling shard, in order.
fn shard_paths(path: &Path) -> Result<Vec<PathBuf>> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    // match "<prefix>-NNNNN-of-MMMMM.gguf"
    let Some(idx) = name.rfind("-of-") else {
        return Ok(vec![path.to_path_buf()]);
    };
    let prefix = match name[..idx].rfind('-') {
        Some(p) => &name[..p],
        None => return Ok(vec![path.to_path_buf()]),
    };
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let mut out: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                n.starts_with(prefix) && n.contains("-of-") && n.ends_with(".gguf")
            })
        })
        .collect();
    out.sort();
    if out.is_empty() {
        bail!("no shards found next to {}", path.display());
    }
    Ok(out)
}

impl Shards {
    pub fn open(path: &Path) -> Result<Self> {
        let paths = shard_paths(path)?;
        if paths.len() > 1 {
            eprintln!("GGUF: {} shards", paths.len());
        }
        let mut files = Vec::with_capacity(paths.len());
        let mut contents = Vec::with_capacity(paths.len());
        for p in &paths {
            let mut f =
                std::fs::File::open(p).with_context(|| format!("opening {}", p.display()))?;
            let c = Content::read(&mut f).with_context(|| format!("parsing {}", p.display()))?;
            files.push(f);
            contents.push(c);
        }
        let meta_index = (0..contents.len())
            .max_by_key(|i| contents[*i].metadata.len())
            .unwrap_or(0);
        Ok(Self {
            files,
            contents,
            meta_index,
        })
    }

    /// Metadata of the shard that actually carries it.
    pub fn meta(&self) -> &HashMap<String, Value> {
        &self.contents[self.meta_index].metadata
    }

    pub fn tensor_count(&self) -> usize {
        self.contents.iter().map(|c| c.tensor_infos.len()).sum()
    }

    /// All tensors across shards, sorted by name.
    pub fn names(&self) -> Vec<(String, usize)> {
        let mut out: Vec<(String, usize)> = Vec::with_capacity(self.tensor_count());
        for (i, c) in self.contents.iter().enumerate() {
            for name in c.tensor_infos.keys() {
                out.push((name.clone(), i));
            }
        }
        out.sort();
        out
    }

    /// Read one tensor from the shard that holds it.
    pub fn read(
        &mut self,
        name: &str,
        shard: usize,
        dev: &Device,
    ) -> Result<candle_core::quantized::QTensor> {
        let info = self.contents[shard]
            .tensor_infos
            .get(name)
            .with_context(|| format!("tensor {name}"))?;
        let offset = self.contents[shard].tensor_data_offset;
        info.read(&mut self.files[shard], offset, dev)
            .with_context(|| format!("reading {name}"))
    }

    /// Shape of a tensor without reading it.
    pub fn shape(&self, name: &str) -> Option<&candle_core::Shape> {
        self.contents
            .iter()
            .find_map(|c| c.tensor_infos.get(name).map(|i| &i.shape))
    }
}

/// Qwen4-Exp-only blocks. Upstream GGUF converters do not publish a fixed naming
/// scheme for these yet, so match on recognisable roles instead of exact strings
/// and let `verify_qwen4` fail closed if something is missing.
fn qwen4_name(layer: &str, tail: &str) -> Option<String> {
    let lower = tail.to_ascii_lowercase();
    let base = format!("model.layers.{layer}");
    // hyper-connections: two per layer (attention half, mlp half) ...
    if lower.contains("hc") || lower.contains("hyper") {
        let which = if lower.contains("mlp") || lower.contains("ffn") {
            "mlp_hyper_connection"
        } else {
            "attn_hyper_connection"
        };
        let role = if lower.contains("norm") {
            "hc_norm.weight"
        } else if lower.contains("down") || lower.contains("mix_down") {
            "input_mix_weight_down.weight"
        } else if lower.contains("up") || lower.contains("mix_up") {
            "input_mix_weight_up.weight"
        } else if lower.contains("inject") {
            "block_inject_weight.weight"
        } else {
            return None;
        };
        return Some(format!("{base}.{which}.{role}"));
    }
    // PLE: hashed n-gram table, projections, norms and the dilated conv.
    if lower.contains("ple") || lower.contains("ngram") {
        let role = if lower.contains("embedding") && lower.contains("ngram") {
            "ple.ple_embedding.ngram_embedding.weight"
        } else if lower.contains("key") && lower.contains("proj") {
            "ple.key_proj.weight"
        } else if lower.contains("value") && lower.contains("proj") {
            "ple.value_proj.weight"
        } else if lower.contains("norm") && lower.contains("key") {
            "ple.norm_key.weight"
        } else if lower.contains("norm") && lower.contains("quer") {
            "ple.norm_query.weight"
        } else if lower.contains("norm") && lower.contains("conv") {
            "ple.norm_conv.weight"
        } else if lower.contains("conv") {
            "ple.conv1d.weight"
        } else {
            return None;
        };
        return Some(format!("{base}.{role}"));
    }
    // QSA token indexer.
    if lower.contains("qsa") || lower.contains("index") {
        let role = if lower.contains("qk") || lower.contains("proj") {
            "self_attn.indexer.index_qk_proj.weight"
        } else if lower.contains("k") && lower.contains("norm") {
            "self_attn.indexer.k_layernorm.weight"
        } else if lower.contains("norm") {
            "self_attn.indexer.q_layernorm.weight"
        } else {
            return None;
        };
        return Some(format!("{base}.{role}"));
    }
    None
}

pub(crate) fn hf_name(name: &str) -> Option<String> {
    if name == "token_embd.weight" {
        return Some("model.embed_tokens.weight".into());
    }
    if name == "output_norm.weight" {
        return Some("model.norm.weight".into());
    }
    if name == "output.weight" {
        return Some("lm_head.weight".into());
    }
    if name == "output_hc_norm.weight" {
        return Some("model.hyper_connection_mixer.hc_norm.weight".into());
    }
    if name == "output_hc_down.weight" {
        return Some("model.hyper_connection_mixer.input_mix_weight_down.weight".into());
    }
    if name == "output_hc_up.weight" {
        return Some("model.hyper_connection_mixer.input_mix_weight_up.weight".into());
    }
    let rest = name.strip_prefix("blk.")?;
    let (layer, tail) = rest.split_once('.')?;
    let base = format!("model.layers.{layer}");
    let mapped = match tail {
        "attn_norm.weight" => "input_layernorm.weight",
        // Post-attention norm: "post_attention_norm" in Gemma, "ffn_norm" elsewhere.
        "post_attention_norm.weight" | "ffn_norm.weight" => "post_attention_layernorm.weight",
        "pre_ffw_norm.weight" => "pre_feedforward_layernorm.weight",
        "post_ffw_norm.weight" => "post_feedforward_layernorm.weight",
        "layer_out_scale.weight" => "layer_scalar",
        "attn_q.weight" => "self_attn.q_proj.weight",
        "attn_k.weight" => "self_attn.k_proj.weight",
        "attn_v.weight" => "self_attn.v_proj.weight",
        "attn_output.weight" => "self_attn.o_proj.weight",
        "attn_q.bias" => "self_attn.q_proj.bias",
        "attn_k.bias" => "self_attn.k_proj.bias",
        "attn_v.bias" => "self_attn.v_proj.bias",
        "attn_q_norm.weight" => "self_attn.q_norm.weight",
        "attn_k_norm.weight" => "self_attn.k_norm.weight",
        "ffn_gate.weight" => "mlp.gate_proj.weight",
        "ffn_up.weight" => "mlp.up_proj.weight",
        "ffn_down.weight" => "mlp.down_proj.weight",
        "ffn_gate_inp.weight" => "mlp.gate.weight",
        // Gated-DeltaNet (linear attention) layers, Qwen 3.5/3.6.
        "attn_qkv.weight" => "linear_attn.in_proj_qkv.weight",
        "attn_gate.weight" => "linear_attn.in_proj_z.weight",
        "ssm_alpha.weight" => "linear_attn.in_proj_a.weight",
        "ssm_beta.weight" => "linear_attn.in_proj_b.weight",
        "ssm_a" => "linear_attn.A_log",
        "ssm_dt.bias" => "linear_attn.dt_bias",
        "ssm_conv1d.weight" => "linear_attn.conv1d.weight",
        "ssm_norm.weight" => "linear_attn.norm.weight",
        "ssm_out.weight" => "linear_attn.out_proj.weight",
        // Always-on shared expert of a sparse MoE block.
        "ffn_gate_shexp.weight" => "mlp.shared_expert.gate_proj.weight",
        "ffn_up_shexp.weight" => "mlp.shared_expert.up_proj.weight",
        "ffn_down_shexp.weight" => "mlp.shared_expert.down_proj.weight",
        "ffn_gate_inp_shexp.weight" => "mlp.shared_expert_gate.weight",
        // Qwen4-Exp: names read from a real qwen4exp checkpoint.
        "hc_attn_norm.weight" => "attn_hyper_connection.hc_norm.weight",
        "hc_attn_down.weight" => "attn_hyper_connection.input_mix_weight_down.weight",
        "hc_attn_up.weight" => "attn_hyper_connection.input_mix_weight_up.weight",
        "hc_attn_inject.weight" => "attn_hyper_connection.block_inject_weight.weight",
        "hc_ffn_norm.weight" => "mlp_hyper_connection.hc_norm.weight",
        "hc_ffn_down.weight" => "mlp_hyper_connection.input_mix_weight_down.weight",
        "hc_ffn_up.weight" => "mlp_hyper_connection.input_mix_weight_up.weight",
        "hc_ffn_inject.weight" => "mlp_hyper_connection.block_inject_weight.weight",
        "indexer.q_proj.weight" => "self_attn.indexer.q_proj.weight",
        "indexer.k_proj.weight" => "self_attn.indexer.k_proj.weight",
        "indexer.q_norm.weight" => "self_attn.indexer.q_layernorm.weight",
        "indexer.k_norm.weight" => "self_attn.indexer.k_layernorm.weight",
        "ple_key.weight" => "ple.key_proj.weight",
        "ple_value.weight" => "ple.value_proj.weight",
        "ple_norm_key.weight" => "ple.norm_key.weight",
        "ple_norm_query.weight" => "ple.norm_query.weight",
        "ple_norm_conv.weight" => "ple.norm_conv.weight",
        "ple_conv1d.weight" => "ple.conv1d.weight",
        other => return qwen4_name(layer, other),
    };
    Some(format!("{base}.{mapped}"))
}

fn hf_arch(arch: &str) -> (&'static str, &'static str) {
    match arch {
        "qwen2" => ("Qwen2ForCausalLM", "qwen2"),
        "qwen3" => ("Qwen3ForCausalLM", "qwen3"),
        "qwen3moe" => ("Qwen3MoeForCausalLM", "qwen3_moe"),
        "gemma" => ("GemmaForCausalLM", "gemma"),
        "gemma2" => ("Gemma2ForCausalLM", "gemma2"),
        "gemma3" => ("Gemma3ForCausalLM", "gemma3_text"),
        // Dense and MoE variants of the Qwen 3.5/3.6/3.8 hybrid stack share the
        // converter's "qwen35" family; the MoE one carries experts.
        "qwen35" => ("Qwen3_5ForCausalLM", "qwen3_5"),
        "qwen35moe" => ("Qwen3_5MoeForCausalLM", "qwen3_5_moe"),
        // Qwen4-Exp: hyper-connections + QSA indexer + PLE.
        "qwen4exp" => ("Qwen4ForCausalLM", "qwen4_exp"),
        "mistral" => ("MistralForCausalLM", "mistral"),
        "mixtral" => ("MixtralForCausalLM", "mixtral"),
        _ => ("LlamaForCausalLM", "llama"),
    }
}

/// Dequantize a GGUF file into `dir` (config.json, tokenizer files, weights),
/// reusing a previous conversion when present.
pub fn convert(path: &Path, tokenizer: Option<&Path>) -> Result<PathBuf> {
    convert_impl(path, tokenizer, true)
}

/// Prepare config + tokenizer for a GGUF without materialising weights, so the
/// model can be run with its quantized blocks kept resident.
pub fn prepare_quantized(path: &Path, tokenizer: Option<&Path>) -> Result<PathBuf> {
    convert_impl(path, tokenizer, false)
}

/// Qwen4-Exp block parameters, using the keys llama.cpp writes for `qwen4exp`
/// (verified against unsloth/Qwen3.8-Flash-Next). `ple.layers` is 0-based in GGUF
/// and 1-based in the model config; the per-layer compress ratios collapse to the
/// single full-attention value the indexer uses.
fn insert_qwen4_meta(
    meta: &HashMap<String, Value>,
    arch: &str,
    obj: &mut serde_json::Map<String, serde_json::Value>,
) {
    let key = |suffix: &str| format!("{arch}.{suffix}");
    for (suffix, field) in [
        ("hyper_connection.count", "hc_count"),
        ("hyper_connection.low_rank", "hc_lowrank"),
        ("attention.indexer.head_count", "indexer_n_heads"),
        ("attention.indexer.key_length", "indexer_head_dim"),
        ("attention.indexer.top_k", "indexer_budget"),
        ("ple.ngram_size", "ngram_size"),
        ("ple.heads_per_ngram", "heads_per_ngram"),
        ("ple.conv_kernel", "ple_conv_kernel_size"),
    ] {
        if let Some(v) = scalar(meta, &key(suffix)) {
            obj.insert(field.into(), serde_json::json!(v as usize));
        }
    }
    // GGUF stores the per-head row width; the config's ple_embed_dim is the width
    // of the PLE embedding, i.e. all heads concatenated (ggml reshapes to
    // ple_head_dim * n_heads before ple_key/ple_value).
    let per_head = scalar(meta, &key("embedding_length_per_layer_input")).map(|v| v as usize);
    let ngram = scalar(meta, &key("ple.ngram_size")).map(|v| v as usize);
    let hpn = scalar(meta, &key("ple.heads_per_ngram")).map(|v| v as usize);
    if let (Some(row), Some(n), Some(h)) = (per_head, ngram, hpn) {
        let nheads = n.saturating_sub(1) * h;
        obj.insert("ple_embed_dim".into(), serde_json::json!(row * nheads));
    }
    let ratio = ints(meta, &key("attention.compress_ratios"))
        .into_iter()
        .max()
        .unwrap_or(0);
    if ratio > 0 {
        obj.insert(
            "indexer_compress_ratio".into(),
            serde_json::json!(ratio as usize),
        );
    }
    let ple_layers: Vec<usize> = ints(meta, &key("ple.layers"))
        .into_iter()
        .map(|i| i as usize + 1)
        .collect();
    if !ple_layers.is_empty() {
        obj.insert("ple_layer_ids".into(), serde_json::json!(ple_layers));
    }
    for (suffix, field) in [
        ("ple.head_offsets", "ple_head_offsets"),
        ("ple.head_vocab_sizes", "ple_head_vocab_sizes"),
        ("ple.layer_multipliers", "ple_layer_multipliers"),
    ] {
        let v = ints(meta, &key(suffix));
        if !v.is_empty() {
            obj.insert(field.into(), serde_json::json!(v));
        }
    }
}

/// Fail closed: if the config declares Qwen4-Exp blocks (hyper-connections, PLE,
/// QSA), every layer that needs them must have its weights. Upstream GGUF naming
/// for these is not settled, so an unmapped tensor must stop the load rather than
/// leave a block silently empty.
pub(crate) fn verify_qwen4(cfg: &crate::model::Config, has: &dyn Fn(&str) -> bool) -> Result<()> {
    use anyhow::bail;
    let mut missing: Vec<String> = Vec::new();
    let layers = cfg.num_hidden_layers;
    if cfg.hc_count() > 1 {
        for i in 0..layers {
            for which in ["attn_hyper_connection", "mlp_hyper_connection"] {
                let n = format!("model.layers.{i}.{which}.hc_norm.weight");
                if !has(&n) {
                    missing.push(n);
                }
            }
        }
        let n = "model.hyper_connection_mixer.hc_norm.weight".to_string();
        if !has(&n) {
            missing.push(n);
        }
    }
    if let Some(ids) = cfg.ple_layer_ids.as_ref().filter(|ids| !ids.is_empty()) {
        for idx in ids {
            let i = idx.saturating_sub(1);
            if i >= layers {
                continue;
            }
            let n = format!("model.layers.{i}.ple.key_proj.weight");
            if !has(&n) {
                missing.push(n);
            }
        }
    }
    if cfg.indexer_n_heads.is_some() {
        for i in 0..layers {
            if cfg.is_linear_layer(i) {
                continue;
            }
            // Some converters emit the fused matrix; others keep q and k apart.
            let p = format!("model.layers.{i}.self_attn.indexer");
            let present = has(&format!("{p}.index_qk_proj.weight"))
                || (has(&format!("{p}.q_proj.weight")) && has(&format!("{p}.k_proj.weight")));
            if !present {
                missing.push(format!("{p}.index_qk_proj.weight"));
            }
        }
    }
    if !missing.is_empty() {
        let shown: Vec<&str> = missing.iter().take(6).map(|s| s.as_str()).collect();
        bail!(
            "this Qwen4-Exp GGUF uses tensor names Mammon does not recognise ({} of {} \
             expected blocks). Examples: {}.\n\
             The config declares hyper-connections/PLE/QSA, so loading without them would \
             produce a wrong model. Please report these names.",
            missing.len(),
            layers,
            shown.join(", ")
        );
    }
    Ok(())
}

fn convert_impl(path: &Path, tokenizer: Option<&Path>, write_weights: bool) -> Result<PathBuf> {
    let dir = cache_dir(path)?;
    let weights = dir.join("model.safetensors");
    let ready = dir.join("config.json").exists() && dir.join("tokenizer.json").exists();
    if ready && (!write_weights || weights.exists()) {
        eprintln!("Using cached conversion {}", dir.display());
        return Ok(dir);
    }
    fs::create_dir_all(&dir)?;

    let mut shards = Shards::open(path)?;
    let meta = shards.meta().clone();
    let meta = &meta;
    let arch = string(meta, "general.architecture").unwrap_or_else(|| "llama".into());
    let (hf_name_arch, model_type) = hf_arch(&arch);
    eprintln!(
        "GGUF: {arch} architecture, {} tensors",
        shards.tensor_count()
    );

    let mut out: HashMap<String, Tensor> = HashMap::new();
    if write_weights {
        for (name, shard) in shards.names() {
            let quantized = shards.read(&name, shard, &Device::Cpu)?;
            let t = quantized
                .dequantize(&Device::Cpu)
                .with_context(|| format!("dequantizing {name}"))?;
            let t = if t.rank() == 1 {
                t
            } else {
                t.to_dtype(DType::BF16)?
            };
            match name.as_str() {
                "token_embd.weight" => {
                    out.insert("model.embed_tokens.weight".into(), t);
                }
                "output_norm.weight" => {
                    out.insert("model.norm.weight".into(), t);
                }
                "output.weight" => {
                    out.insert("lm_head.weight".into(), t);
                }
                // MoE experts are stacked in a 3-D tensor; store one module per expert.
                "x" => {}
                other if other.ends_with("_exps.weight") => {
                    let proj = match other.rsplit_once("ffn_").map(|(_, r)| r) {
                        Some(r) => r,
                        None => bail!("unexpected expert tensor {other}"),
                    };
                    let (kind, hf) = if proj == "gate_exps.weight" {
                        ("gate_proj", "gate_proj")
                    } else if proj == "up_exps.weight" {
                        ("up_proj", "up_proj")
                    } else if proj == "down_exps.weight" {
                        ("down_proj", "down_proj")
                    } else {
                        bail!("unexpected expert tensor {other}");
                    };
                    let _ = kind;
                    let (experts, _, _) =
                        t.dims3().with_context(|| format!("{other} is not 3-D"))?;
                    let layer = other
                        .strip_prefix("blk.")
                        .and_then(|r| r.split('.').next())
                        .with_context(|| format!("unexpected name {other}"))?
                        .to_string();
                    for e in 0..experts {
                        let slice = t.narrow(0, e, 1)?.squeeze(0)?.contiguous()?;
                        out.insert(
                            format!("model.layers.{layer}.mlp.experts.{e}.{hf}.weight"),
                            slice,
                        );
                    }
                }
                // A single fused PLE table shared by the (normally one) PLE layer;
                // GGUF stores the layer index 0-based and the model config is 1-based.
                "per_layer_token_embd.weight" => {
                    if let Some(&first) = ints(meta, &format!("{arch}.ple.layers")).first() {
                        out.insert(
                            format!(
                                "model.layers.{first}.ple.ple_embedding.ngram_embedding.weight"
                            ),
                            t,
                        );
                    }
                }
                other => match hf_name(other) {
                    Some(hf) => {
                        out.insert(hf, t);
                    }
                    // Vision towers and other non-text tensors are not needed.
                    None => eprintln!("  skipping unhandled tensor {other}"),
                },
            }
        }
    }

    // The converter stores the indexer as two projections; the model expects the
    // fused (q rows, then k rows) matrix that Hugging Face uses.
    let n_mapped_layers = out
        .keys()
        .filter_map(|k| k.split(".layers.").nth(1))
        .filter_map(|rest| rest.split('.').next())
        .filter_map(|i| i.parse::<usize>().ok())
        .max()
        .map(|m| m + 1)
        .unwrap_or(0);
    for i in 0..n_mapped_layers {
        let q = out
            .get(&format!("model.layers.{i}.self_attn.indexer.q_proj.weight"))
            .cloned();
        let k = out
            .get(&format!("model.layers.{i}.self_attn.indexer.k_proj.weight"))
            .cloned();
        if let (Some(q), Some(k)) = (q, k) {
            out.insert(
                format!("model.layers.{i}.self_attn.indexer.index_qk_proj.weight"),
                Tensor::cat(&[&q, &k], 0)?,
            );
        }
    }

    // Fail closed if the config declares blocks whose weights did not map. The
    // quantized loader verifies the real names itself, so only the dequantising
    // path (where `out` holds the mapped tensors) can check here.
    if write_weights {
        let mapped = out.clone();
        let cfg_value = serde_json::json!({
            "hidden_size": scalar(meta, &format!("{arch}.embedding_length")).unwrap_or(0.0) as usize,
            "num_hidden_layers": scalar(meta, &format!("{arch}.block_count")).unwrap_or(0.0) as usize,
            "num_attention_heads": scalar(meta, &format!("{arch}.attention.head_count")).unwrap_or(1.0) as usize,
            "intermediate_size": scalar(meta, &format!("{arch}.feed_forward_length")).unwrap_or(1.0) as usize,
            "hc_count": scalar(meta, &format!("{arch}.hc_count")),
            "indexer_n_heads": scalar(meta, &format!("{arch}.indexer_n_heads")),
        });
        if let Ok(cfg) = serde_json::from_value::<crate::model::Config>(cfg_value) {
            verify_qwen4(&cfg, &|n: &str| mapped.contains_key(n))?;
        }
    }

    // --- config.json -------------------------------------------------------
    let hidden = scalar(meta, &format!("{arch}.embedding_length"))
        .context("missing embedding_length")? as usize;
    let layers =
        scalar(meta, &format!("{arch}.block_count")).context("missing block_count")? as usize;
    // Multi-token-prediction blocks are extra heads, not decoder layers.
    let nextn = scalar(meta, &format!("{arch}.nextn_predict_layers")).unwrap_or(0.0) as usize;
    let layers = layers.saturating_sub(nextn);
    let heads = scalar(meta, &format!("{arch}.attention.head_count"))
        .context("missing head_count")? as usize;
    let kv_heads =
        scalar(meta, &format!("{arch}.attention.head_count_kv")).unwrap_or(heads as f64) as usize;
    let inter = scalar(meta, &format!("{arch}.feed_forward_length")).unwrap_or(hidden as f64 * 4.0)
        as usize;
    let key_length = scalar(meta, &format!("{arch}.attention.key_length")).unwrap_or(0.0) as usize;
    let head_dim = if key_length > 0 {
        key_length
    } else {
        hidden / heads
    };
    let eps = scalar(meta, &format!("{arch}.attention.layer_norm_rms_epsilon")).unwrap_or(1e-6);
    let rope_theta = scalar(meta, &format!("{arch}.rope.freq_base")).unwrap_or(10_000.0);
    let ctx_len = scalar(meta, &format!("{arch}.context_length")).unwrap_or(8192.0) as usize;
    let experts = scalar(meta, &format!("{arch}.expert_count")).unwrap_or(0.0) as usize;
    let experts_per_tok =
        scalar(meta, &format!("{arch}.expert_used_count")).unwrap_or(2.0) as usize;
    let moe_inter = scalar(meta, &format!("{arch}.expert_feed_forward_length"))
        .unwrap_or(inter as f64) as usize;
    let vocab = shards
        .shape("token_embd.weight")
        .and_then(|s| s.dims().first().copied())
        .unwrap_or(0);
    let tied = shards.shape("output.weight").is_none();

    let mut cfg = serde_json::json!({
        "architectures": [hf_name_arch],
        "model_type": model_type,
        "hidden_size": hidden,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "intermediate_size": inter,
        "rms_norm_eps": eps,
        "rope_theta": rope_theta,
        "max_position_embeddings": ctx_len,
        "vocab_size": vocab,
        "tie_word_embeddings": tied,
    });
    let obj = cfg.as_object_mut().context("config is not an object")?;

    if let Some(kind) = string(meta, &format!("{arch}.rope.scaling.type")) {
        let factor = scalar(meta, &format!("{arch}.rope.scaling.factor")).unwrap_or(1.0);
        obj.insert(
            "rope_scaling".into(),
            serde_json::json!({"type": kind, "factor": factor}),
        );
    }
    if arch.starts_with("gemma") {
        obj.insert(
            "hidden_activation".into(),
            serde_json::json!("gelu_pytorch_tanh"),
        );
    }
    if let Some(v) = scalar(meta, &format!("{arch}.attention.logit_softcapping")) {
        obj.insert("attn_logit_softcapping".into(), serde_json::json!(v));
    }
    if let Some(v) = scalar(meta, &format!("{arch}.final_logit_softcapping")) {
        obj.insert("final_logit_softcapping".into(), serde_json::json!(v));
    }
    if let Some(v) = scalar(meta, &format!("{arch}.attention.sliding_window")) {
        obj.insert("sliding_window".into(), serde_json::json!(v as usize));
    }
    if arch.starts_with("gemma") {
        // Gemma 2 scales queries by 1/sqrt(query_pre_attn_scalar), not head_dim.
        obj.insert("query_pre_attn_scalar".into(), serde_json::json!(head_dim));
        if arch == "gemma3" {
            obj.insert("rope_local_base_freq".into(), serde_json::json!(10_000.0));
        }
    }
    if experts > 0 {
        obj.insert("num_experts".into(), serde_json::json!(experts));
        obj.insert(
            "num_experts_per_tok".into(),
            serde_json::json!(experts_per_tok),
        );
        obj.insert("moe_intermediate_size".into(), serde_json::json!(moe_inter));
    }
    // Hybrid gated-DeltaNet stack (Qwen 3.5/3.6): linear-attention layers mixed
    // with full attention every `full_attention_interval` blocks.
    if let Some(group) = scalar(meta, &format!("{arch}.ssm.group_count")) {
        let state = scalar(meta, &format!("{arch}.ssm.state_size")).unwrap_or(128.0);
        let inner = scalar(meta, &format!("{arch}.ssm.inner_size")).unwrap_or(hidden as f64 * 2.0);
        let vheads = scalar(meta, &format!("{arch}.ssm.time_step_rank")).unwrap_or(inner / state);
        obj.insert(
            "linear_num_key_heads".into(),
            serde_json::json!(group as usize),
        );
        obj.insert(
            "linear_key_head_dim".into(),
            serde_json::json!(state as usize),
        );
        obj.insert(
            "linear_num_value_heads".into(),
            serde_json::json!(vheads as usize),
        );
        obj.insert(
            "linear_value_head_dim".into(),
            serde_json::json!((inner / vheads.max(1.0)) as usize),
        );
        if let Some(k) = scalar(meta, &format!("{arch}.ssm.conv_kernel")) {
            obj.insert(
                "linear_conv_kernel_dim".into(),
                serde_json::json!(k as usize),
            );
        }
        if let Some(iv) = scalar(meta, &format!("{arch}.full_attention_interval")) {
            obj.insert(
                "full_attention_interval".into(),
                serde_json::json!(iv as usize),
            );
        }
        if let Some(rd) = scalar(meta, &format!("{arch}.rope.dimension_count")) {
            obj.insert(
                "partial_rotary_factor".into(),
                serde_json::json!(rd / head_dim.max(1) as f64),
            );
        }
        obj.insert("attn_output_gate".into(), serde_json::json!(true));
        obj.insert("norm_one_plus".into(), serde_json::json!(true));
        if let Some(sh) = scalar(meta, &format!("{arch}.expert_shared_feed_forward_length")) {
            obj.insert(
                "shared_expert_intermediate_size".into(),
                serde_json::json!(sh as usize),
            );
        }
    }
    // Qwen4-Exp block parameters the loader needs to rebuild the hyper-connections,
    // indexer and PLE blocks (the values are not derivable from shapes alone).
    insert_qwen4_meta(meta, &arch, obj);
    fs::write(dir.join("config.json"), serde_json::to_string_pretty(&cfg)?)?;

    // --- tokenizer ---------------------------------------------------------
    let tokens = strings(meta, "tokenizer.ggml.tokens");
    let merges = merge_pairs(meta, &tokens);
    let bos_id = scalar(meta, "tokenizer.ggml.bos_token_id").map(|v| v as u32);
    let eos_id = scalar(meta, "tokenizer.ggml.eos_token_id").map(|v| v as u32);
    let chat_template = string(meta, "tokenizer.chat_template");
    let token_of =
        |id: Option<u32>| -> Option<String> { id.and_then(|i| tokens.get(i as usize).cloned()) };

    let gguf_tok_model = string(meta, "tokenizer.ggml.model").unwrap_or_default();
    let specials = special_tokens(meta, &tokens);
    let built: Option<tokenizers::Tokenizer> =
        if gguf_tok_model == "gpt2" && !tokens.is_empty() && !merges.is_empty() {
            Some(bpe_tokenizer(&tokens, &merges, &specials)?)
        } else if matches!(gguf_tok_model.as_str(), "llama" | "spm") && !tokens.is_empty() {
            Some(spm_tokenizer(
                &tokens,
                &floats(meta, "tokenizer.ggml.scores"),
                unk_id(meta, &tokens),
                &specials,
            )?)
        } else {
            None
        };

    if let Some(tok) = built {
        tok.save(dir.join("tokenizer.json"), false)
            .map_err(|e| anyhow::anyhow!("writing tokenizer.json: {e}"))?;
        let mut tcfg = serde_json::json!({"tokenizer_class": "PreTrainedTokenizerFast"});
        if let Some(t) = &chat_template {
            tcfg["chat_template"] = serde_json::json!(t);
        }
        if let Some(t) = token_of(bos_id) {
            tcfg["bos_token"] = serde_json::json!(t);
            tcfg["pad_token"] = serde_json::json!(t);
        }
        if let Some(t) = token_of(eos_id) {
            tcfg["eos_token"] = serde_json::json!(t);
        }
        if let Some(id) = eos_id {
            tcfg["eos_token_id"] = serde_json::json!(id);
        }
        fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::to_string_pretty(&tcfg)?,
        )?;
    } else if let Some(extra) = tokenizer {
        fs::copy(extra, dir.join("tokenizer.json")).context("copying --tokenizer file")?;
        if let Some(t) = &chat_template {
            fs::write(
                dir.join("tokenizer_config.json"),
                serde_json::to_string_pretty(&serde_json::json!({"chat_template": t}))?,
            )?;
        }
    } else if let Some(sibling) = path
        .parent()
        .map(|d| d.join("tokenizer.json"))
        .filter(|p| p.exists())
    {
        fs::copy(sibling, dir.join("tokenizer.json")).context("copying tokenizer.json")?;
    } else {
        bail!(
            "cannot rebuild the tokenizer of this GGUF (tokenizer.ggml.model = '{gguf_tok_model}', \
             {} tokens, {} merges).\n\
             Put the model's tokenizer.json next to the .gguf file, or pass --tokenizer <file>.",
            tokens.len(),
            merges.len()
        );
    }

    if write_weights {
        let shared = out
            .keys()
            .filter(|k| k.contains("shared_expert") && k.ends_with("down_proj.weight"))
            .count();
        if shared > 0 {
            eprintln!("  {shared} shared-expert projections imported");
        }
        candle_core::safetensors::save(&out, weights).context("writing converted weights")?;
    }
    Ok(dir)
}

#[cfg(test)]
mod shard_tests {
    use super::shard_paths;
    use std::path::Path;

    #[test]
    fn finds_all_shards_in_order_and_ignores_other_files() {
        let dir = std::env::temp_dir().join("mammon-shard-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for n in [
            "m-00002-of-00003.gguf",
            "m-00001-of-00003.gguf",
            "m-00003-of-00003.gguf",
        ] {
            std::fs::write(dir.join(n), b"").unwrap();
        }
        // unrelated files must not be picked up
        std::fs::write(dir.join("other-00001-of-00009.gguf"), b"").unwrap();
        std::fs::write(dir.join("m-tokenizer.json"), b"").unwrap();

        let start = dir.join("m-00002-of-00003.gguf");
        let found = shard_paths(&start).unwrap();
        let names: Vec<String> = found
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().to_string())
            .collect();
        assert_eq!(
            names,
            vec![
                "m-00001-of-00003.gguf",
                "m-00002-of-00003.gguf",
                "m-00003-of-00003.gguf"
            ]
        );
    }

    #[test]
    fn single_file_is_its_own_set() {
        let p = Path::new("/tmp/qwen05-q4km.gguf");
        let found = shard_paths(p).unwrap();
        assert_eq!(found, vec![p.to_path_buf()]);
    }
}

#[cfg(test)]
mod qwen4_verify_tests {
    use super::verify_qwen4;
    use crate::model::Config;

    fn cfg() -> Config {
        serde_json::from_value(serde_json::json!({
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "intermediate_size": 64,
            "layer_types": ["linear_attention", "qwen_sparse_attention"],
            "hc_count": 2,
            "indexer_n_heads": 1,
            "ple_layer_ids": [1],
            "ple_embed_dim": 32,
        }))
        .unwrap()
    }

    fn hc_and_ple(n: &str) -> bool {
        n.ends_with(".hc_norm.weight") || n.ends_with(".ple.key_proj.weight")
    }

    #[test]
    fn accepts_split_indexer_and_complete_blocks() {
        let has = |n: &str| {
            hc_and_ple(n)
                || n == "model.layers.1.self_attn.indexer.q_proj.weight"
                || n == "model.layers.1.self_attn.indexer.k_proj.weight"
        };
        verify_qwen4(&cfg(), &has).unwrap();
    }

    #[test]
    fn rejects_half_mapped_indexer() {
        let has = |n: &str| hc_and_ple(n) || n == "model.layers.1.self_attn.indexer.q_proj.weight";
        let err = verify_qwen4(&cfg(), &has).unwrap_err().to_string();
        assert!(err.contains("index_qk_proj"), "{err}");
    }
}

/// Grounded in the real headers of unsloth/Qwen3.8-Flash-Next (qwen4exp).
#[cfg(test)]
mod qwen4_real_meta_tests {
    use super::{hf_name, insert_qwen4_meta, verify_qwen4};
    use crate::model::Config;
    use candle_core::quantized::gguf_file::Value;
    use std::collections::HashMap;

    fn arr(vs: &[u32]) -> Value {
        Value::Array(vs.iter().map(|v| Value::U32(*v)).collect())
    }

    fn real_meta() -> HashMap<String, Value> {
        let mut m = HashMap::new();
        for (k, v) in [
            ("hyper_connection.count", 4),
            ("hyper_connection.low_rank", 320),
            ("attention.indexer.head_count", 4),
            ("attention.indexer.key_length", 128),
            ("attention.indexer.top_k", 2048),
            ("ple.ngram_size", 3),
            ("ple.heads_per_ngram", 8),
            ("ple.conv_kernel", 4),
            ("embedding_length_per_layer_input", 160),
        ] {
            m.insert(format!("qwen4exp.{k}"), Value::U32(v));
        }
        m.insert(
            "qwen4exp.attention.compress_ratios".into(),
            arr(&[0, 0, 0, 4]),
        );
        m.insert("qwen4exp.ple.layers".into(), arr(&[1]));
        m.insert(
            "qwen4exp.ple.head_offsets".into(),
            arr(&[0, 20000003, 40000026, 60000059]),
        );
        m.insert(
            "qwen4exp.ple.head_vocab_sizes".into(),
            arr(&[20000003, 20000023, 20000033, 20000047]),
        );
        m.insert(
            "qwen4exp.ple.layer_multipliers".into(),
            arr(&[
                23703573157769u64 as u32,
                20109073645365u64 as u32,
                8052911324071u64 as u32,
            ]),
        );
        m
    }

    #[test]
    fn metadata_becomes_a_usable_config() {
        let mut cfg = serde_json::json!({
            "hidden_size": 2560,
            "num_hidden_layers": 48,
            "num_attention_heads": 24,
            "intermediate_size": 6144,
            "full_attention_interval": 4,
        });
        insert_qwen4_meta(&real_meta(), "qwen4exp", cfg.as_object_mut().unwrap());
        let c: Config = serde_json::from_value(cfg).unwrap();
        assert_eq!(c.hc_count, Some(4));
        assert_eq!(c.hc_lowrank, Some(320));
        assert_eq!(c.indexer_n_heads, Some(4));
        assert_eq!(c.indexer_head_dim, Some(128));
        assert_eq!(c.indexer_budget, Some(2048));
        assert_eq!(c.indexer_compress_ratio, Some(4));
        // 0-based GGUF layer 1 becomes 1-based config layer 2.
        assert_eq!(c.ple_layer_ids, Some(vec![2]));
        assert_eq!(c.ngram_size, Some(3));
        assert_eq!(c.heads_per_ngram, Some(8));
        assert_eq!(c.ple_conv_kernel_size, Some(4));
        // GGUF row width is per-head (160); the config wants all 16 heads (2560).
        assert_eq!(c.ple_embed_dim, Some(2560));
        assert_eq!(c.ple_layer_multipliers.as_ref().map(Vec::len), Some(3));
        // Full attention every 4th block; the indexer lives there.
        assert!(c.is_linear_layer(2));
        assert!(!c.is_linear_layer(3));
        // A complete block set (split indexer included) satisfies the verifier.
        let has = |n: &str| {
            n.ends_with(".hc_norm.weight")
                || n.ends_with(".ple.key_proj.weight")
                || n.ends_with(".indexer.q_proj.weight")
                || n.ends_with(".indexer.k_proj.weight")
                || n.ends_with("index_qk_proj.weight")
        };
        verify_qwen4(&c, &has).unwrap();
    }

    #[test]
    fn every_real_tensor_role_maps_to_a_model_name() {
        let suffixes = [
            "attn_gate.weight",
            "attn_k.weight",
            "attn_k_norm.weight",
            "attn_output.weight",
            "attn_q.weight",
            "attn_q_norm.weight",
            "attn_qkv.weight",
            "attn_v.weight",
            "ffn_down_shexp.weight",
            "ffn_gate_inp.weight",
            "ffn_gate_inp_shexp.weight",
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "hc_attn_down.weight",
            "hc_attn_inject.weight",
            "hc_attn_norm.weight",
            "hc_attn_up.weight",
            "hc_ffn_down.weight",
            "hc_ffn_inject.weight",
            "hc_ffn_norm.weight",
            "hc_ffn_up.weight",
            "indexer.k_norm.weight",
            "indexer.k_proj.weight",
            "indexer.q_norm.weight",
            "indexer.q_proj.weight",
            "ple_conv1d.weight",
            "ple_key.weight",
            "ple_norm_conv.weight",
            "ple_norm_key.weight",
            "ple_norm_query.weight",
            "ple_value.weight",
            "ssm_a",
            "ssm_alpha.weight",
            "ssm_beta.weight",
            "ssm_conv1d.weight",
            "ssm_dt.bias",
            "ssm_norm.weight",
            "ssm_out.weight",
        ];
        for s in suffixes {
            assert!(
                hf_name(&format!("blk.0.{s}")).is_some(),
                "unmapped blk.0.{s}"
            );
        }
        for g in [
            "token_embd.weight",
            "output.weight",
            "output_hc_down.weight",
        ] {
            assert!(hf_name(g).is_some(), "unmapped {g}");
        }
        assert_eq!(
            hf_name("blk.3.hc_attn_down.weight").as_deref(),
            Some("model.layers.3.attn_hyper_connection.input_mix_weight_down.weight")
        );
        assert_eq!(
            hf_name("blk.3.indexer.k_proj.weight").as_deref(),
            Some("model.layers.3.self_attn.indexer.k_proj.weight")
        );
        assert_eq!(
            hf_name("blk.1.ple_conv1d.weight").as_deref(),
            Some("model.layers.1.ple.conv1d.weight")
        );
        // The fused PLE table is global; the loader places it on the PLE layer.
        assert!(hf_name("per_layer_token_embd.weight").is_none());
    }
}
