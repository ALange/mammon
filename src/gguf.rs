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

/// GGUF tensor name -> Hugging Face name. `None` for tensors Mammon does not use.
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
        _ => return None,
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
        "qwen35moe" => ("Qwen3_5MoeForCausalLM", "qwen3_5_moe"),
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

fn convert_impl(path: &Path, tokenizer: Option<&Path>, write_weights: bool) -> Result<PathBuf> {
    let dir = cache_dir(path)?;
    let weights = dir.join("model.safetensors");
    let ready = dir.join("config.json").exists() && dir.join("tokenizer.json").exists();
    if ready && (!write_weights || weights.exists()) {
        eprintln!("Using cached conversion {}", dir.display());
        return Ok(dir);
    }
    fs::create_dir_all(&dir)?;

    let mut file = fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let content =
        Content::read(&mut file).with_context(|| format!("parsing {}", path.display()))?;
    let meta = &content.metadata;
    let arch = string(meta, "general.architecture").unwrap_or_else(|| "llama".into());
    let (hf_name_arch, model_type) = hf_arch(&arch);
    eprintln!(
        "GGUF: {arch} architecture, {} tensors",
        content.tensor_infos.len()
    );

    let mut names: Vec<&String> = content.tensor_infos.keys().collect();
    names.sort();
    let mut out: HashMap<String, Tensor> = HashMap::new();
    if write_weights {
        for name in names {
            let info = &content.tensor_infos[name];
            let quantized = info
                .read(&mut file, content.tensor_data_offset, &Device::Cpu)
                .with_context(|| format!("reading tensor {name}"))?;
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
    let vocab = content
        .tensor_infos
        .get("token_embd.weight")
        .map(|i| i.shape.dims().first().copied().unwrap_or(0))
        .unwrap_or(0);
    let tied = !content.tensor_infos.contains_key("output.weight");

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
    let obj = cfg.as_object_mut().unwrap();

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
