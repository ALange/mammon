//! GGUF writing: export an ablated model as a llama.cpp-loadable `.gguf`
//! without any external tooling.
//!
//! Weights are written as F16 (F32 for 1-D tensors such as norms), which every
//! llama.cpp build reads.

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use half::f16;
use std::collections::HashMap;
use std::io::{BufWriter, Seek, Write};
use std::path::Path;

const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF"
const GGUF_VERSION: u32 = 3;
const ALIGNMENT: u64 = 32;

// GGUF value types.
const T_UINT32: u32 = 4;
const T_FLOAT32: u32 = 6;
const T_STRING: u32 = 8;
const T_ARRAY: u32 = 9;

// GGML tensor types.
const GGML_F32: u32 = 0;
const GGML_F16: u32 = 1;
const GGML_Q4_0: u32 = 2;
const GGML_Q5_0: u32 = 6;
const GGML_Q8_0: u32 = 8;
const GGML_Q4_K: u32 = 12;
const GGML_Q5_K: u32 = 13;
const GGML_Q6_K: u32 = 14;

/// Output quantization for GGUF export.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Quant {
    /// Half precision: lossless for bf16 sources.
    F16,
    /// 8-bit blocks: ~2x smaller, near-lossless.
    Q8_0,
    /// 4-bit blocks: ~4x smaller, the classic small-file choice.
    Q4_0,
    /// 4-bit K-quants for most tensors, 6-bit for the sensitive ones.
    Q4KM,
    /// 5-bit K-quants, 6-bit for the sensitive ones.
    Q5KM,
    /// 6-bit K-quants throughout.
    Q6K,
}

impl Quant {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "f16" | "none" => Some(Self::F16),
            "q8_0" | "q8" => Some(Self::Q8_0),
            "q4_0" | "q4" => Some(Self::Q4_0),
            "q4_k_m" | "q4k" | "q4_k" => Some(Self::Q4KM),
            "q5_k_m" | "q5k" | "q5_k" => Some(Self::Q5KM),
            "q6_k" | "q6k" | "q6" => Some(Self::Q6K),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
            Self::Q4KM => "q4_k_m",
            Self::Q5KM => "q5_k_m",
            Self::Q6K => "q6_k",
        }
    }
    /// Tensor-level K-quant choice: the "_M" mixes keep 6 bits for the tensors
    /// that hurt most (value/output projections and the down projection).
    /// Names may be Hugging Face or GGUF spellings.
    fn k_type(self, name: &str) -> candle_core::quantized::GgmlDType {
        use candle_core::quantized::GgmlDType::*;
        let sensitive = name.contains("self_attn.v_proj")
            || name.contains("attn_v")
            || name.contains("down_proj")
            || name.contains("ffn_down")
            || name.ends_with("lm_head.weight")
            || name == "output.weight";
        match self {
            Self::Q6K => Q6K,
            Self::Q5KM if sensitive => Q6K,
            Self::Q5KM => Q5K,
            _ if sensitive => Q6K,
            _ => Q4K,
        }
    }
}

/// Q5_0: one f16 scale plus 32 5-bit values per block of 32.
/// Used as the fallback for K-quants when a row is not 256-aligned, exactly as
/// llama.cpp does (its own Q4_K_M files store those rows as Q5_0).
fn quantize_q5_0(xs: &[f32]) -> Vec<u8> {
    let imax = xs
        .iter()
        .enumerate()
        .fold((0usize, -1.0f32), |(bi, bm), (i, x)| {
            if x.abs() > bm {
                (i, x.abs())
            } else {
                (bi, bm)
            }
        })
        .0;
    let d = xs[imax] / -16.0;
    let id = if d == 0.0 { 0.0 } else { 1.0 / d };
    let q: Vec<u8> = xs
        .iter()
        .map(|x| (x * id + 16.5).trunc().clamp(0.0, 31.0) as u8)
        .collect();
    let mut out = Vec::with_capacity(22);
    out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
    let mut qh = [0u8; 4];
    for (i, q) in q.iter().enumerate() {
        if (q >> 4) & 1 == 1 {
            qh[i / 8] |= 1 << (i % 8);
        }
    }
    out.extend_from_slice(&qh);
    for i in 0..16 {
        out.push((q[i] & 0x0F) | ((q[i + 16] & 0x0F) << 4));
    }
    out
}

/// Q8_0: one f16 scale plus 32 int8 values per block of 32.
fn quantize_q8_0(xs: &[f32]) -> Vec<u8> {
    let amax = xs.iter().fold(0f32, |m, x| m.max(x.abs()));
    let d = amax / 127.0;
    let id = if d == 0.0 { 0.0 } else { 1.0 / d };
    let mut out = Vec::with_capacity(34);
    out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
    for &x in xs {
        // roundf: half away from zero, like ggml.
        out.push((x * id).round().clamp(-127.0, 127.0) as i8 as u8);
    }
    out
}

/// Q4_0: one f16 scale plus 32 4-bit values per block of 32.
/// Nibbles are packed low-first, with the second half of the block in the high nibbles.
fn quantize_q4_0(xs: &[f32]) -> Vec<u8> {
    let imax = xs
        .iter()
        .enumerate()
        .fold((0usize, -1.0f32), |(bi, bm), (i, x)| {
            // First index of the largest magnitude, like argmax.
            if x.abs() > bm {
                (i, x.abs())
            } else {
                (bi, bm)
            }
        })
        .0;
    let d = xs[imax] / -8.0;
    let id = if d == 0.0 { 0.0 } else { 1.0 / d };
    let nibbles: Vec<u8> = xs
        .iter()
        .map(|x| (x * id + 8.5).trunc().clamp(0.0, 15.0) as u8)
        .collect();
    let mut out = Vec::with_capacity(18);
    out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
    for i in 0..16 {
        out.push(nibbles[i] | (nibbles[i + 16] << 4));
    }
    out
}

/// Quantize a tensor for GGUF storage. 1-D tensors (norms) stay F32 and
/// tensors whose row width is not a block multiple fall back to F16.
fn encode_tensor(
    t: &Tensor,
    quant: Quant,
    hf_name: &str,
    imatrix: Option<&crate::imatrix::Imatrix>,
) -> Result<(u32, Vec<u8>, bool)> {
    use candle_core::quantized::{GgmlDType, QTensor};

    let t = t.to_device(&Device::Cpu)?.contiguous()?;
    if t.rank() <= 1 {
        let v = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        return Ok((
            GGML_F32,
            v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            false,
        ));
    }
    let cols = *t.dims().last().unwrap_or(&0);
    let f16 = || -> Result<(u32, Vec<u8>, bool)> {
        let v = t.to_dtype(DType::F16)?.flatten_all()?.to_vec1::<f16>()?;
        Ok((
            GGML_F16,
            v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            false,
        ))
    };

    // K-quants: candle implements llama.cpp's reference block quantizer, so the
    // scale search (and therefore quality) matches the upstream one.
    if matches!(quant, Quant::Q4KM | Quant::Q5KM | Quant::Q6K) {
        let dtype = quant.k_type(hf_name);
        let k_block = GgmlDType::Q4K.block_size();
        if cols % k_block != 0 {
            // Same fallback llama.cpp uses: 5-bit blocks keep the file small.
            if cols % 32 != 0 {
                eprintln!("  warning: {hf_name} width {cols} is not 32-aligned; storing as F16");
                return f16();
            }
            let v = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let mut bytes = Vec::with_capacity(v.len() / 32 * 22);
            for blk in v.chunks(32) {
                bytes.extend_from_slice(&quantize_q5_0(blk));
            }
            return Ok((GGML_Q5_0, bytes, false));
        }
        let src = t.to_dtype(DType::F32)?.contiguous()?;
        let weights = imatrix.and_then(|im| im.weights(hf_name, cols));
        let weighted = weights.is_some();
        let qt = match weights {
            Some(w) => QTensor::quantize_imatrix(&src, w, dtype),
            None => QTensor::quantize(&src, dtype),
        }
        .with_context(|| format!("quantizing {hf_name}"))?;
        let id = match dtype {
            GgmlDType::Q6K => GGML_Q6_K,
            GgmlDType::Q5K => GGML_Q5_K,
            _ => GGML_Q4_K,
        };
        return Ok((id, qt.data()?.to_vec(), weighted));
    }

    let block = 32;
    if quant == Quant::F16 || cols % block != 0 {
        if cols % block != 0 {
            eprintln!("  warning: width {cols} is not a multiple of {block}; storing as F16");
        }
        return f16();
    }
    let v = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let per_block = if quant == Quant::Q8_0 { 34 } else { 18 };
    let mut bytes = Vec::with_capacity(v.len() / block * per_block);
    for blk in v.chunks(block) {
        let quantized = match quant {
            Quant::Q8_0 => quantize_q8_0(blk),
            _ => quantize_q4_0(blk),
        };
        bytes.extend_from_slice(&quantized);
    }
    Ok((
        if quant == Quant::Q8_0 {
            GGML_Q8_0
        } else {
            GGML_Q4_0
        },
        bytes,
        false,
    ))
}

enum Value {
    U32(u32),
    F32(f32),
    Str(String),
    StrArray(Vec<String>),
    I32Array(Vec<i32>),
    F32Array(Vec<f32>),
}

struct Entry {
    key: String,
    value: Value,
}

fn push_u32(e: &mut Vec<Entry>, key: &str, v: usize) {
    e.push(Entry {
        key: key.into(),
        value: Value::U32(v as u32),
    });
}

fn push_f32(e: &mut Vec<Entry>, key: &str, v: f64) {
    e.push(Entry {
        key: key.into(),
        value: Value::F32(v as f32),
    });
}

fn write_str<W: Write>(w: &mut W, s: &str) -> Result<()> {
    w.write_all(&(s.len() as u64).to_le_bytes())?;
    w.write_all(s.as_bytes())?;
    Ok(())
}

fn write_value<W: Write>(w: &mut W, v: &Value) -> Result<()> {
    match v {
        Value::U32(x) => {
            w.write_all(&T_UINT32.to_le_bytes())?;
            w.write_all(&x.to_le_bytes())?;
        }
        Value::F32(x) => {
            w.write_all(&T_FLOAT32.to_le_bytes())?;
            w.write_all(&x.to_le_bytes())?;
        }
        Value::Str(s) => {
            w.write_all(&T_STRING.to_le_bytes())?;
            write_str(w, s)?;
        }
        Value::StrArray(items) => {
            w.write_all(&T_ARRAY.to_le_bytes())?;
            w.write_all(&T_STRING.to_le_bytes())?;
            w.write_all(&(items.len() as u64).to_le_bytes())?;
            for s in items {
                write_str(w, s)?;
            }
        }
        Value::I32Array(items) => {
            w.write_all(&T_ARRAY.to_le_bytes())?;
            w.write_all(&5u32.to_le_bytes())?; // INT32
            w.write_all(&(items.len() as u64).to_le_bytes())?;
            for x in items {
                w.write_all(&x.to_le_bytes())?;
            }
        }
        Value::F32Array(items) => {
            w.write_all(&T_ARRAY.to_le_bytes())?;
            w.write_all(&T_FLOAT32.to_le_bytes())?;
            w.write_all(&(items.len() as u64).to_le_bytes())?;
            for x in items {
                w.write_all(&x.to_le_bytes())?;
            }
        }
    }
    Ok(())
}

/// HF tensor name -> GGUF tensor name.
fn gguf_name(hf: &str, gemma_sandwich: bool) -> Option<String> {
    if hf.ends_with("embed_tokens.weight") {
        return Some("token_embd.weight".into());
    }
    if hf.ends_with(".norm.weight") && !hf.contains("layers.") {
        return Some("output_norm.weight".into());
    }
    if hf == "lm_head.weight" {
        return Some("output.weight".into());
    }
    let layer: String = hf.split(".layers.").nth(1)?.split('.').next()?.to_string();
    let tail = hf.split(".layers.").nth(1)?.split_once('.')?.1;
    let mapped = match tail {
        "input_layernorm.weight" => "attn_norm.weight",
        "post_attention_layernorm.weight" => {
            if gemma_sandwich {
                "post_attention_norm.weight"
            } else {
                "ffn_norm.weight"
            }
        }
        "pre_feedforward_layernorm.weight" => "pre_ffw_norm.weight",
        "post_feedforward_layernorm.weight" => "post_ffw_norm.weight",
        "layer_scalar" => "layer_out_scale.weight",
        "self_attn.q_proj.weight" => "attn_q.weight",
        "self_attn.k_proj.weight" => "attn_k.weight",
        "self_attn.v_proj.weight" => "attn_v.weight",
        "self_attn.o_proj.weight" => "attn_output.weight",
        "self_attn.q_proj.bias" => "attn_q.bias",
        "self_attn.k_proj.bias" => "attn_k.bias",
        "self_attn.v_proj.bias" => "attn_v.bias",
        "self_attn.q_norm.weight" => "attn_q_norm.weight",
        "self_attn.k_norm.weight" => "attn_k_norm.weight",
        "mlp.gate_proj.weight" | "block_sparse_moe.gate_proj.weight" => "ffn_gate.weight",
        "mlp.up_proj.weight" | "block_sparse_moe.up_proj.weight" => "ffn_up.weight",
        "mlp.down_proj.weight" | "block_sparse_moe.down_proj.weight" => "ffn_down.weight",
        "mlp.gate.weight" | "block_sparse_moe.gate.weight" => "ffn_gate_inp.weight",
        "mlp.shared_expert_gate.weight" | "block_sparse_moe.shared_expert_gate.weight" => {
            "ffn_gate_inp_shexp.weight"
        }
        _ => return None,
    };
    Some(format!("blk.{layer}.{mapped}"))
}

/// Collect the expert stacks llama.cpp expects (`ffn_*_exps`) from either the
/// fused 3-D layout or one module per expert.
fn expert_stacks(
    tensors: &HashMap<String, Tensor>,
    layers: usize,
    arch_prefix: &[&str],
) -> Result<HashMap<String, Tensor>> {
    let mut out = HashMap::new();
    for l in 0..layers {
        for (kind, suffix, fused_name) in [
            ("gate", "gate_proj.weight", "gate_up_proj"),
            ("up", "up_proj.weight", "gate_up_proj"),
            ("down", "down_proj.weight", "down_proj"),
        ] {
            let mut parts: Vec<Tensor> = Vec::new();
            // Fused: split the 3-D tensor in expert order.
            let fused = arch_prefix
                .iter()
                .find_map(|p| tensors.get(&format!("model.layers.{l}.{p}.experts.{fused_name}")));
            if let Some(t) = fused {
                let (experts, rows, _cols) = t.dims3()?;
                for e in 0..experts {
                    let e_t = t.narrow(0, e, 1)?.squeeze(0)?.contiguous()?;
                    parts.push(if fused_name == "gate_up_proj" {
                        let half = rows / 2;
                        let off = if kind == "gate" { 0 } else { half };
                        e_t.narrow(0, off, half)?.contiguous()?
                    } else {
                        e_t
                    });
                }
            } else {
                for e in 0..64 {
                    let mut found = None;
                    for p in arch_prefix {
                        for name in [
                            format!("model.layers.{l}.{p}.experts.{e}.{suffix}"),
                            format!("model.layers.{l}.{p}.experts.{e}.w1.weight"),
                            format!("model.layers.{l}.{p}.experts.{e}.w3.weight"),
                            format!("model.layers.{l}.{p}.experts.{e}.w2.weight"),
                        ] {
                            let want = match (
                                kind,
                                name.ends_with("w1.weight"),
                                name.ends_with("w3.weight"),
                                name.ends_with("w2.weight"),
                            ) {
                                ("gate", true, _, _)
                                | ("up", _, true, _)
                                | ("down", _, _, true) => true,
                                (_, _, _, _) => false,
                            };
                            if want {
                                if let Some(t) = tensors.get(&name) {
                                    found = Some(t.clone());
                                }
                            }
                        }
                    }
                    match found {
                        Some(t) => parts.push(t),
                        None => break,
                    }
                }
            }
            if !parts.is_empty() {
                out.insert(
                    format!("blk.{l}.ffn_{kind}_exps.weight"),
                    Tensor::stack(&parts, 0)?,
                );
            }
        }
        // Shared expert projections keep their own names.
        for p in arch_prefix {
            for (suffix, gguf) in [
                ("gate_proj.weight", "ffn_gate_shexp.weight"),
                ("up_proj.weight", "ffn_up_shexp.weight"),
                ("down_proj.weight", "ffn_down_shexp.weight"),
            ] {
                for shared in ["shared_expert", "shared_experts"] {
                    let key = format!("model.layers.{l}.{p}.{shared}.{suffix}");
                    if let Some(t) = tensors.get(&key) {
                        out.insert(format!("blk.{l}.{gguf}"), t.clone());
                    }
                }
            }
        }
    }
    Ok(out)
}

fn tokenizer_fields(directory: &Path, entries: &mut Vec<Entry>) -> Result<()> {
    let tj: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(directory.join("tokenizer.json"))?)
            .context("parsing tokenizer.json for GGUF export")?;
    let tcfg: serde_json::Value = std::fs::read_to_string(directory.join("tokenizer_config.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or(serde_json::Value::Null);

    let model_kind = tj["model"]["type"].as_str().unwrap_or("BPE");
    let mut tokens: Vec<(u32, String, f32)> = Vec::new();
    if let Some(vocab) = tj["model"]["vocab"].as_object() {
        for (token, id) in vocab {
            if let Some(id) = id.as_u64() {
                tokens.push((id as u32, token.clone(), 0.0));
            }
        }
    }
    if let Some(vocab) = tj["model"]["vocab"].as_array() {
        for (i, item) in vocab.iter().enumerate() {
            let token = item[0].as_str().unwrap_or_default().to_string();
            let score = item[1].as_f64().unwrap_or(0.0) as f32;
            tokens.push((i as u32, token, score));
        }
    }
    if tokens.is_empty() {
        bail!("tokenizer.json has no vocabulary");
    }
    let mut specials: Vec<(u32, bool)> = Vec::new();
    if let Some(added) = tj["added_tokens"].as_array() {
        for t in added {
            if let Some(id) = t["id"].as_u64() {
                specials.push((id as u32, t["special"].as_bool().unwrap_or(false)));
            }
        }
    }
    let max_id = tokens.iter().map(|t| t.0).max().unwrap_or(0) + 1;
    let mut by_id: Vec<Option<String>> = vec![None; max_id as usize];
    let mut scores: Vec<f32> = vec![0.0; max_id as usize];
    for (id, token, score) in tokens {
        if let Some(slot) = by_id.get_mut(id as usize) {
            *slot = Some(token);
            scores[id as usize] = score;
        }
    }
    let tokens: Vec<String> = by_id.into_iter().map(|t| t.unwrap_or_default()).collect();

    let is_spm = model_kind.eq_ignore_ascii_case("unigram");
    entries.push(Entry {
        key: "tokenizer.ggml.model".into(),
        value: Value::Str(if is_spm { "llama" } else { "gpt2" }.into()),
    });
    entries.push(Entry {
        key: "tokenizer.ggml.tokens".into(),
        value: Value::StrArray(tokens.clone()),
    });

    // Token types: 3 = control, 6 = byte fallback, 1 = normal.
    let special_ids: std::collections::HashSet<u32> = specials
        .iter()
        .filter(|(_, special)| *special)
        .map(|(id, _)| *id)
        .collect();
    let types: Vec<i32> = (0..tokens.len() as u32)
        .map(|id| {
            let t = &tokens[id as usize];
            if t.starts_with("<0x") && t.ends_with('>') {
                6
            } else if special_ids.contains(&id)
                || (t.starts_with('<') && t.ends_with('>') && t.len() > 2)
            {
                3
            } else {
                1
            }
        })
        .collect();
    entries.push(Entry {
        key: "tokenizer.ggml.token_type".into(),
        value: Value::I32Array(types),
    });

    if is_spm {
        entries.push(Entry {
            key: "tokenizer.ggml.scores".into(),
            value: Value::F32Array(scores),
        });
        let unk = tj["model"]["unk_id"].as_u64().unwrap_or(0) as u32;
        push_u32(entries, "tokenizer.ggml.unknown_token_id", unk as usize);
    } else if let Some(merges) = tj["model"]["merges"].as_array() {
        let merges: Vec<String> = merges
            .iter()
            .filter_map(|m| {
                m.as_str().map(String::from).or_else(|| {
                    let a = m.get(0)?.as_str()?;
                    let b = m.get(1)?.as_str()?;
                    Some(format!("{a} {b}"))
                })
            })
            .collect();
        entries.push(Entry {
            key: "tokenizer.ggml.merges".into(),
            value: Value::StrArray(merges),
        });
    }

    let id_of = |key: &str| tcfg[key].as_u64().map(|v| v as u32);
    if let Some(id) = id_of("bos_token_id") {
        push_u32(entries, "tokenizer.ggml.bos_token_id", id as usize);
    }
    if let Some(id) = id_of("eos_token_id") {
        push_u32(entries, "tokenizer.ggml.eos_token_id", id as usize);
    }
    if let Some(t) = tcfg["chat_template"].as_str() {
        entries.push(Entry {
            key: "tokenizer.chat_template".into(),
            value: Value::Str(t.to_string()),
        });
    }
    Ok(())
}

/// Write `path` as a GGUF file holding `tensors` (Hugging Face names).
#[allow(clippy::too_many_arguments)]
pub fn write(
    path: &Path,
    arch: &str,
    cfg: &crate::model::Config,
    layers: usize,
    experts: usize,
    shared_experts: usize,
    tensors: &HashMap<String, Tensor>,
    tokenizer_dir: &Path,
    model_name: &str,
    quant: Quant,
    imatrix: Option<&crate::imatrix::Imatrix>,
) -> Result<()> {
    let gemma_sandwich = tensors
        .keys()
        .any(|k| k.ends_with("pre_feedforward_layernorm.weight"));
    let mut entries: Vec<Entry> = Vec::new();
    entries.push(Entry {
        key: "general.architecture".into(),
        value: Value::Str(arch.into()),
    });
    entries.push(Entry {
        key: "general.name".into(),
        value: Value::Str(model_name.into()),
    });
    entries.push(Entry {
        key: "general.alignment".into(),
        value: Value::U32(ALIGNMENT as u32),
    });

    let p = |k: &str| format!("{arch}.{k}");
    push_u32(
        &mut entries,
        &p("context_length"),
        cfg.max_position_embeddings.unwrap_or(8192),
    );
    push_u32(&mut entries, &p("embedding_length"), cfg.hidden_size);
    push_u32(&mut entries, &p("block_count"), layers);
    push_u32(
        &mut entries,
        &p("feed_forward_length"),
        cfg.intermediate_size,
    );
    push_u32(
        &mut entries,
        &p("attention.head_count"),
        cfg.num_attention_heads,
    );
    push_u32(&mut entries, &p("attention.head_count_kv"), cfg.nkv());
    push_u32(&mut entries, &p("attention.key_length"), cfg.hd());
    push_f32(
        &mut entries,
        &p("attention.layer_norm_rms_epsilon"),
        cfg.rms_norm_eps,
    );
    push_f32(&mut entries, &p("rope.freq_base"), cfg.rope_theta());
    if let Some(w) = cfg.window() {
        push_u32(&mut entries, &p("attention.sliding_window"), w);
    }
    if let Some(v) = cfg.attn_logit_softcapping {
        push_f32(&mut entries, &p("attention.logit_softcapping"), v);
    }
    if let Some(v) = cfg.final_logit_softcapping {
        push_f32(&mut entries, &p("final_logit_softcapping"), v);
    }
    if experts > 0 {
        push_u32(&mut entries, &p("expert_count"), experts);
        push_u32(&mut entries, &p("expert_used_count"), cfg.experts_per_tok());
        push_u32(
            &mut entries,
            &p("expert_feed_forward_length"),
            cfg.moe_intermediate_size.unwrap_or(cfg.intermediate_size),
        );
        if shared_experts > 0 {
            push_u32(&mut entries, &p("expert_shared_count"), shared_experts);
        }
    }
    tokenizer_fields(tokenizer_dir, &mut entries)?;

    // Tensor payloads: (gguf name, dims reversed, ggml type, bytes).
    let mut payloads: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    let mut weighted = 0usize;
    let mut push_tensor = |name: String, t: &Tensor| -> Result<()> {
        let t = t.to_device(&Device::Cpu)?.contiguous()?;
        let dims: Vec<u64> = t.dims().iter().rev().map(|d| *d as u64).collect();
        let (ggml_type, bytes, used_imatrix) = encode_tensor(&t, quant, &name, imatrix)?;
        if used_imatrix {
            weighted += 1;
        }
        payloads.push((name, dims, ggml_type, bytes));
        Ok(())
    };

    for (name, t) in tensors {
        match gguf_name(name, gemma_sandwich) {
            Some(gguf) => push_tensor(gguf, t)?,
            // Expert stacks and shared experts are assembled below.
            None => {
                let is_expert = name.contains(".experts");
                let is_shared = name.contains("shared_expert");
                if !is_expert && !is_shared {
                    eprintln!("  skipping tensor {name} (no GGUF equivalent)");
                }
            }
        }
    }
    for (name, t) in expert_stacks(tensors, layers, &["mlp", "block_sparse_moe"])? {
        push_tensor(name, &t)?;
    }
    payloads.sort_by(|a, b| a.0.cmp(&b.0));
    if let Some(im) = imatrix {
        eprintln!(
            "  imatrix: {weighted} tensors weighted ({} entries loaded)",
            im.len()
        );
    }

    // Header + metadata + tensor infos, then aligned data.
    let mut out = BufWriter::new(std::fs::File::create(path)?);
    out.write_all(&GGUF_MAGIC.to_le_bytes())?;
    out.write_all(&GGUF_VERSION.to_le_bytes())?;
    out.write_all(&(payloads.len() as u64).to_le_bytes())?;
    out.write_all(&(entries.len() as u64).to_le_bytes())?;
    for entry in &entries {
        write_str(&mut out, &entry.key)?;
        write_value(&mut out, &entry.value)?;
    }
    let mut offset: u64 = 0;
    for (name, dims, ggml_type, bytes) in &payloads {
        write_str(&mut out, name)?;
        out.write_all(&(dims.len() as u32).to_le_bytes())?;
        for d in dims {
            out.write_all(&d.to_le_bytes())?;
        }
        out.write_all(&ggml_type.to_le_bytes())?;
        out.write_all(&offset.to_le_bytes())?;
        offset += bytes.len() as u64;
        offset = offset.div_ceil(ALIGNMENT) * ALIGNMENT;
    }
    let mut written = out.stream_position()?;
    let pad = written.div_ceil(ALIGNMENT) * ALIGNMENT - written;
    out.write_all(&vec![0u8; pad as usize])?;
    written += pad;
    let _ = written;
    for (_, _, _, bytes) in &payloads {
        out.write_all(bytes)?;
        let pad = (bytes.len() as u64).div_ceil(ALIGNMENT) * ALIGNMENT - bytes.len() as u64;
        out.write_all(&vec![0u8; pad as usize])?;
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_sizes_match_the_gguf_spec() {
        let xs: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) / 7.0).collect();
        assert_eq!(quantize_q8_0(&xs).len(), 34);
        assert_eq!(quantize_q4_0(&xs).len(), 18);
    }

    #[test]
    fn q8_0_round_trip_is_close() {
        let xs: Vec<f32> = (0..32)
            .map(|i| ((i * 37 % 23) as f32 - 11.0) * 0.1)
            .collect();
        let block = quantize_q8_0(&xs);
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        for (i, x) in xs.iter().enumerate() {
            let q = block[2 + i] as i8 as f32 * d;
            assert!((q - x).abs() <= d / 2.0 + 1e-6, "{q} vs {x}");
        }
    }

    #[test]
    fn q5_0_block_sizes() {
        let xs: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) / 5.0).collect();
        let block = quantize_q5_0(&xs);
        assert_eq!(block.len(), 22);
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
        for i in 0..32 {
            let low = if i < 16 {
                block[6 + i] & 0x0F
            } else {
                block[6 + i - 16] >> 4
            };
            let q = low | (((qh >> i) & 1) as u8) << 4;
            let deq = (q as f32 - 16.0) * d;
            assert!(
                (deq - xs[i]).abs() <= d.abs() / 2.0 + 1e-6,
                "{deq} vs {}",
                xs[i]
            );
        }
    }

    #[test]
    fn q4_0_packs_all_32_values() {
        let xs: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.25).collect();
        let block = quantize_q4_0(&xs);
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let mut vals = Vec::new();
        for j in 0..16 {
            vals.push((block[2 + j] & 0x0F) as f32 - 8.0);
        }
        for j in 0..16 {
            vals.push((block[2 + j] >> 4) as f32 - 8.0);
        }
        for (q, x) in vals.iter().zip(&xs) {
            assert!((q * d - x).abs() <= d.abs() / 2.0 + 1e-6, "{q}*{d} vs {x}");
        }
    }
}
