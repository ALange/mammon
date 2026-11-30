//! Decoder-only model support for the llama family (llama / mistral / qwen2 /
//! qwen3 / gemma 1-3), including sparse mixture-of-experts blocks.
//!
//! Loads from safetensors with the standard Hugging Face tensor names, captures
//! the residual stream, and does batched KV-cached greedy generation.

use anyhow::{bail, Context, Result};
use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{DType, Device, Tensor, D};
use candle_nn::{ops, Module, VarBuilder};
use serde::Deserialize;
use std::sync::Arc;

fn default_eps() -> f64 {
    1e-6
}
fn default_theta() -> f64 {
    10_000.0
}

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default)]
    pub head_dim: Option<usize>,
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub rope_theta: Option<f64>,
    #[serde(default)]
    pub rope_local_base_freq: Option<f64>,
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
    #[serde(default)]
    pub max_position_embeddings: Option<usize>,
    #[serde(default)]
    pub vocab_size: Option<usize>,
    #[serde(default)]
    pub architectures: Vec<String>,
    // Tie is detected from the checkpoint (absence of lm_head.weight).
    #[serde(default)]
    #[allow(dead_code)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub hidden_activation: Option<String>,
    #[serde(default)]
    pub hidden_act: Option<String>,
    #[serde(default)]
    pub query_pre_attn_scalar: Option<f64>,
    #[serde(default)]
    pub attn_logit_softcapping: Option<f64>,
    #[serde(default)]
    pub final_logit_softcapping: Option<f64>,
    #[serde(default)]
    pub sliding_window: Option<usize>,
    #[serde(default)]
    pub use_sliding_window: Option<bool>,
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    // MoE (qwen3_moe style fused experts, or mixtral style per-expert modules).
    #[serde(default)]
    pub num_experts: Option<usize>,
    #[serde(default)]
    pub num_local_experts: Option<usize>,
    #[serde(default)]
    pub num_experts_per_tok: Option<usize>,
    #[serde(default)]
    pub num_experts_per_token: Option<usize>,
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    // Hybrid linear-attention blocks (qwen3.5 / qwen3.6 MoE).
    #[serde(default)]
    pub linear_num_key_heads: Option<usize>,
    #[serde(default)]
    pub linear_num_value_heads: Option<usize>,
    #[serde(default)]
    pub linear_key_head_dim: Option<usize>,
    #[serde(default)]
    pub linear_value_head_dim: Option<usize>,
    #[serde(default)]
    pub linear_conv_kernel_dim: Option<usize>,
    #[serde(default)]
    pub full_attention_interval: Option<usize>,
    #[serde(default)]
    pub attn_output_gate: Option<bool>,
    #[serde(default)]
    pub partial_rotary_factor: Option<f64>,
    #[serde(default)]
    pub norm_one_plus: Option<bool>,
    #[serde(default)]
    pub model_type: Option<String>,
    // Qwen4-Exp: recognised so it can be rejected with a reason, not mis-parsed.
    #[serde(default)]
    pub hc_count: Option<usize>,
    /// Informational: the low-rank width is implied by the checkpoint tensors.
    #[serde(default)]
    #[allow(dead_code)]
    pub hc_lowrank: Option<usize>,
    #[serde(default)]
    pub ple_layer_ids: Option<Vec<usize>>,
    #[serde(default)]
    pub ple_embed_dim: Option<usize>,
    #[serde(default)]
    #[allow(dead_code)]
    pub ngram_size: Option<usize>,
    #[serde(default)]
    pub ple_conv_kernel_size: Option<usize>,
    #[serde(default)]
    pub heads_per_ngram: Option<usize>,
    #[serde(default)]
    pub ngram_vocab_size_base: Option<usize>,
    #[serde(default)]
    pub make_ngram_vocab_size_divisible_by: Option<usize>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,
    // Present when a GGUF supplies the hashed n-gram tables directly.
    #[serde(default)]
    pub ple_head_vocab_sizes: Option<Vec<u64>>,
    #[serde(default)]
    pub ple_head_offsets: Option<Vec<u64>>,
    #[serde(default)]
    pub ple_layer_multipliers: Option<Vec<u64>>,
    #[serde(default)]
    pub indexer_n_heads: Option<usize>,
    #[serde(default)]
    pub indexer_kv_heads: Option<usize>,
    #[serde(default)]
    pub indexer_head_dim: Option<usize>,
    #[serde(default)]
    pub indexer_budget: Option<usize>,
    #[serde(default)]
    pub indexer_compress_ratio: Option<usize>,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Act {
    Silu,
    GeluTanh,
    GeluErf,
}

impl Config {
    pub fn nkv(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }
    pub fn hd(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }
    pub fn eps(&self) -> f32 {
        self.rms_norm_eps as f32
    }
    pub fn arch(&self) -> String {
        self.architectures
            .first()
            .cloned()
            .unwrap_or_else(|| "unknown".into())
    }
    /// Norms scaled by `(1 + weight)` (Gemma, Qwen 3.5/3.6) instead of `weight`.
    pub fn norm_1p(&self) -> bool {
        self.norm_one_plus.unwrap_or_else(|| {
            self.is_gemma()
                || self
                    .model_type
                    .as_deref()
                    .is_some_and(|m| m.starts_with("qwen3_5") || m.starts_with("qwen4"))
        })
    }
    /// True for a gated-DeltaNet (linear attention) block.
    pub fn is_linear_layer(&self, i: usize) -> bool {
        if let Some(types) = &self.layer_types {
            if let Some(t) = types.get(i) {
                return t.contains("linear");
            }
        }
        match self.full_attention_interval {
            Some(iv) if iv > 1 => !(i + 1).is_multiple_of(iv),
            _ => false,
        }
    }
    pub fn has_linear_layers(&self) -> bool {
        self.linear_num_key_heads.is_some() || self.linear_num_value_heads.is_some()
    }
    /// Fraction of each head that gets rotary embeddings (1.0 = full).
    pub fn rotary_dim(&self) -> usize {
        let hd = self.hd();
        match self.partial_rotary_factor {
            Some(f) if f < 1.0 && f > 0.0 => ((hd as f64 * f) as usize).clamp(2, hd),
            _ => hd,
        }
    }
    pub fn attn_q_gate(&self) -> bool {
        self.attn_output_gate.unwrap_or(false)
    }
    /// Number of parallel residual streams (Qwen4-Exp hyper-connections).
    pub fn hc_count(&self) -> usize {
        self.hc_count.unwrap_or(1)
    }
    pub fn is_hyper(&self) -> bool {
        self.hc_count() > 1
    }
    pub fn ngram_size(&self) -> usize {
        self.ngram_size.unwrap_or(3)
    }
    pub fn heads_per_ngram(&self) -> usize {
        self.heads_per_ngram.unwrap_or(8)
    }
    pub fn eos_id(&self) -> u64 {
        match &self.eos_token_id {
            Some(serde_json::Value::Number(n)) => n.as_u64().unwrap_or(0),
            Some(serde_json::Value::Array(a)) => a.first().and_then(|v| v.as_u64()).unwrap_or(0),
            _ => 0,
        }
    }
    /// Gemma scales embeddings by sqrt(hidden) and uses `(1 + w)` RMSNorm.
    pub fn is_gemma(&self) -> bool {
        self.arch().to_lowercase().contains("gemma")
    }
    pub fn act(&self) -> Act {
        match self
            .hidden_activation
            .as_deref()
            .or(self.hidden_act.as_deref())
            .unwrap_or("silu")
        {
            "gelu_pytorch_tanh" | "gelu_new" | "gelu_tanh" | "gelu" => Act::GeluTanh,
            "gelu_python" | "gelu_exact" => Act::GeluErf,
            _ => Act::Silu,
        }
    }
    pub fn experts(&self) -> usize {
        self.num_experts.or(self.num_local_experts).unwrap_or(0)
    }
    pub fn experts_per_tok(&self) -> usize {
        self.num_experts_per_tok
            .or(self.num_experts_per_token)
            .unwrap_or(2)
    }
    pub fn is_moe(&self) -> bool {
        self.experts() > 0
    }
    pub fn attn_scale(&self) -> f64 {
        let denom = self.query_pre_attn_scalar.unwrap_or(self.hd() as f64);
        1.0 / denom.sqrt()
    }
    /// Gemma 3 leaves `rope_theta` null and defaults to 1e6 (1e4 for local layers).
    pub fn rope_theta(&self) -> f64 {
        self.rope_theta.unwrap_or_else(|| {
            if self.arch().to_lowercase().contains("gemma3") {
                1_000_000.0
            } else {
                default_theta()
            }
        })
    }
    pub fn local_rope_theta(&self) -> f64 {
        self.rope_local_base_freq
            .unwrap_or_else(|| self.rope_theta().min(10_000.0))
    }
    /// Effective sliding-attention window, if the model actually uses one.
    /// Qwen2 stores `sliding_window: 0` plus `use_sliding_window: false`.
    pub fn window(&self) -> Option<usize> {
        if self.use_sliding_window == Some(false) {
            return None;
        }
        self.sliding_window.filter(|w| *w > 1)
    }
    /// Sliding-attention layer (Gemma 2/3 alternate local and global layers).
    pub fn is_local_layer(&self, i: usize) -> bool {
        match &self.layer_types {
            Some(types) => types
                .get(i)
                .map(|t| t.contains("sliding") || t == "local")
                .unwrap_or(false),
            None => self.window().is_some() && i.is_multiple_of(2),
        }
    }
}

/// Flatten `{"text_config": {...}}` wrappers used by multimodal checkpoints.
pub fn text_config(value: &serde_json::Value) -> &serde_json::Value {
    value.get("text_config").unwrap_or(value)
}

/// A linear weight that is either dense or block-quantized.
///
/// Quantized weights stay in their block format in memory (a 4-bit 35B model is
/// ~21 GiB instead of ~70 GiB as bf16) and are dequantized inside the matmul.
#[derive(Clone)]
pub enum W {
    Dense(Tensor),
    Quant(Arc<QMatMul>, DType),
}

impl W {
    /// x @ W^T for x of shape (..., in_features).
    fn mm(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            W::Dense(w) => Ok(x.broadcast_matmul(&w.t()?)?),
            W::Quant(q, _) => Ok(q.forward(x)?),
        }
    }

    /// Materialize as f32 (used by abliteration and dense export).
    pub fn to_f32(&self) -> Result<Tensor> {
        match self {
            W::Dense(w) => Ok(w.to_dtype(DType::F32)?),
            W::Quant(q, _) => Ok(q.dequantize_f16()?.to_dtype(DType::F32)?),
        }
    }

    pub fn dtype(&self) -> DType {
        match self {
            W::Dense(w) => w.dtype(),
            W::Quant(_, dt) => *dt,
        }
    }

    /// Replace this weight with new values, keeping the storage kind.
    pub fn with_values(&self, f32_values: Tensor, dev: &Device) -> Result<W> {
        match self {
            W::Dense(_) => Ok(W::Dense(f32_values.to_dtype(self.dtype())?.to_device(dev)?)),
            W::Quant(q, _) => {
                let dtype = match q.as_ref() {
                    QMatMul::QTensor(t) => t.dtype(),
                    _ => GgmlDType::F16,
                };
                // quantize_onto takes a CPU source and uploads the blocks to `dev`,
                // so the dequantized matrix never has to live on the GPU.
                let src = f32_values.to_device(&Device::Cpu)?.contiguous()?;
                let qt = QTensor::quantize_onto(&src, dtype, dev)
                    .context("re-quantizing ablated weights")?;
                Ok(W::Quant(Arc::new(QMatMul::from_qtensor(qt)?), self.dtype()))
            }
        }
    }

    pub fn from_arc(qt: Arc<QTensor>) -> Result<W> {
        let dtype = qt.dtype();
        let stored = match dtype {
            GgmlDType::F32 => DType::F32,
            GgmlDType::F16 => DType::F16,
            GgmlDType::BF16 => DType::BF16,
            _ => DType::F32,
        };
        Ok(W::Quant(Arc::new(QMatMul::from_arc(qt)?), stored))
    }
}

#[derive(Clone)]
pub struct Expert {
    pub gate: W, // (I, H)
    pub up: W,   // (I, H)
    pub down: W, // (H, I)
}

/// Gated DeltaNet block used by the linear-attention layers of Qwen 3.5/3.6.
#[derive(Clone)]
pub struct LinearAttn {
    /// hidden -> 2*key_dim + value_dim
    pub qkv: W,
    /// hidden -> value_dim (gate for the output norm)
    pub z: W,
    /// hidden -> num_v_heads (time step)
    pub a: W,
    /// hidden -> num_v_heads (beta)
    pub b: W,
    /// depthwise causal conv, (conv_dim, kernel)
    pub conv: Tensor,
    pub a_log: Tensor,
    pub dt_bias: Tensor,
    /// gated RMSNorm weight over the value head dim
    pub norm: Tensor,
    /// value_dim -> hidden
    pub out: W,
}

/// Hyper-connection mixer (Qwen4-Exp): turns `hc_count` parallel residual
/// streams into one block input, and scatters the block output back into them.
#[derive(Clone)]
pub struct Hc {
    /// norm over each stream separately, scaled by (1 + w)
    pub norm: Tensor,
    pub mix_down: W,
    pub mix_up: W,
    /// per-stream injection weights; absent on the final mix-down
    pub inject: Option<W>,
}

impl Indexer {
    /// Indexer query norm: `(1 + w)` RMSNorm over the head dim.
    fn q_norm_applied(&self, qk: &Tensor, ni: usize, hd: usize, eps: f32) -> Result<Tensor> {
        let (b, t) = (qk.dim(0)?, qk.dim(1)?);
        let q = qk.narrow(D::Minus1, 0, ni * hd)?.reshape((b, t, ni, hd))?;
        let mean = q.sqr()?.mean_keepdim(D::Minus1)?;
        let normed = q.broadcast_div(&(mean + eps as f64)?.sqrt()?)?;
        let scaled = normed.broadcast_mul(&self.q_norm.affine(1.0, 1.0)?)?;
        Ok(scaled.reshape((b, t, ni * hd))?.contiguous()?)
    }
}

/// splitmix64, as used to derive the per-layer n-gram multipliers.
fn splitmix64(mut v: u64) -> u64 {
    v = v.wrapping_add(0x9E37_79B9_7F4A_7C15);
    v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    v ^ (v >> 31)
}

fn is_prime(v: u64) -> bool {
    if v < 2 {
        return false;
    }
    if v.is_multiple_of(2) {
        return v == 2;
    }
    let mut d = 3u64;
    while d * d <= v {
        if v.is_multiple_of(d) {
            return false;
        }
        d += 2;
    }
    true
}

fn nth_prime_after(start: u64, count: u64) -> u64 {
    let (mut prime, mut found) = (start, 0u64);
    while found < count {
        prime += 1;
        while !is_prime(prime) {
            prime += 1;
        }
        found += 1;
    }
    prime
}

/// Per-layer n-gram multipliers (odd, derived from the layer index and seed).
fn layer_multipliers(unigram_vocab: u64, ngram_size: usize, ple_index: u64, seed: u64) -> Vec<u64> {
    let max_long = i64::MAX as u64;
    let multiplier_max = max_long / unigram_vocab.max(1);
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed = seed.wrapping_add(10007u64.wrapping_mul(ple_index));
    (0..ngram_size)
        .map(|i| {
            let value = base_seed.wrapping_add(0x9E37_79B9_7F4A_7C15u64.wrapping_mul(i as u64 + 1));
            2 * (splitmix64(value) % half_bound) + 1
        })
        .collect()
}

/// Per-layer hashed n-gram embedding (Qwen4-Exp PLE).
#[derive(Clone)]
pub struct Ple {
    /// (padded_vocab, head_dim_per_ngram * ngram_heads)
    pub embedding: Tensor,
    pub key_proj: W,
    pub value_proj: W,
    pub norm_key: Tensor,
    pub norm_query: Tensor,
    pub norm_conv: Tensor,
    /// depthwise causal conv over the injected features, (hc*H, k)
    pub conv: Tensor,
    pub multipliers: Vec<u64>,
    pub head_vocab: Vec<u64>,
    pub head_offsets: Vec<u64>,
}

/// QSA token indexer (Qwen4-Exp): picks which past tokens a query may attend to.
#[derive(Clone)]
pub struct Indexer {
    pub qk_proj: W,
    /// `(1 + w)` norms over the indexer head dim
    pub q_norm: Tensor,
    pub k_norm: Tensor,
}

#[derive(Clone)]
pub struct Layer {
    /// Absent on Qwen4-Exp, where the hyper-connection mixer normalises.
    pub ln1: Option<Tensor>,
    pub ln2: Option<Tensor>,
    pub ln3: Option<Tensor>,
    pub ln4: Option<Tensor>,
    pub hc_attn: Option<Hc>,
    pub hc_mlp: Option<Hc>,
    pub indexer: Option<Indexer>,
    pub ple: Option<Ple>,
    /// Present on full-attention layers only (linear layers use `lin`).
    pub q: Option<W>,
    pub k: Option<W>,
    pub v: Option<W>,
    pub o: Option<W>,
    /// Present on gated-DeltaNet layers instead of q/k/v/o.
    pub lin: Option<LinearAttn>,
    pub qb: Option<Tensor>,
    pub kb: Option<Tensor>,
    pub vb: Option<Tensor>,
    pub q_norm: Option<Tensor>,
    pub k_norm: Option<Tensor>,
    pub ffn: Ffn,
    pub layer_scalar: Option<Tensor>,
}

/// Dense or mixture-of-experts feed-forward block.
#[derive(Clone)]
pub struct Ffn {
    /// Top-k router (experts x hidden).
    pub router: Option<W>,
    pub experts: Vec<Expert>,
    /// Always-on expert, added to the routed output (Qwen2-MoE, DeepSeek).
    pub shared: Option<Expert>,
    /// Sigmoid gate on the shared expert's output (hidden -> 1).
    pub shared_gate: Option<W>,
    /// Dense MLP projections, used when `experts` is empty.
    pub gate: Option<W>,
    pub up: Option<W>,
    pub down: Option<W>,
}

#[derive(Clone)]
pub struct Weights {
    pub embed: Tensor,
    pub layers: Vec<Layer>,
    /// Final norm; absent when a hyper-connection mix-down replaces it.
    pub norm: Option<Tensor>,
    /// Final hyper-connection mix-down (Qwen4-Exp); replaces `norm` when present.
    pub hc_out: Option<Hc>,
    /// `None` when tied to the embedding matrix.
    pub lm_head: Option<W>,
}

pub struct Cache {
    pub k: Vec<Tensor>,
    pub v: Vec<Tensor>,
    pub len: usize,
    /// Conv window and recurrent state for linear-attention layers.
    pub lin_conv: Vec<Tensor>,
    pub lin_state: Vec<Tensor>,
    /// PLE short-conv windows and token-id windows, one per layer.
    pub ple_conv: Vec<Tensor>,
    pub ple_ids: Vec<Tensor>,
}

pub struct Model {
    pub cfg: Config,
    pub dev: Device,
    /// Global and (for local layers) sliding-window RoPE tables.
    cos: Tensor,
    sin: Tensor,
    local_cos: Tensor,
    local_sin: Tensor,
}

fn linear<S: Into<candle_core::Shape>>(vb: &VarBuilder, name: &str, shape: S) -> Result<Tensor> {
    vb.get(shape, name)
        .with_context(|| format!("tensor {name}"))
}

/// Load an optional tensor, but never silently drop one that exists: a shape
/// mismatch must surface instead of changing the model's behaviour.
fn optional(vb: &VarBuilder, name: &str, shape: usize) -> Result<Option<Tensor>> {
    if !vb.contains_tensor(name) {
        return Ok(None);
    }
    Ok(Some(linear(vb, name, shape)?))
}

/// Load a linear weight whose output width is not known from the config
/// (e.g. a shared expert with its own intermediate size).
fn any_linear(vb: &VarBuilder, name: &str) -> Result<Tensor> {
    let t = vb
        .get_unchecked(name)
        .with_context(|| format!("tensor {name}"))?;
    Ok(t.to_dtype(vb.dtype())?)
}

fn mat(x: &Tensor, w: &W, b: Option<&Tensor>) -> Result<Tensor> {
    let y = w.mm(x)?;
    match b {
        Some(b) => Ok(y.broadcast_add(b)?),
        None => Ok(y),
    }
}

/// Additive causal mask for left-padded batches: real tokens see only real
/// tokens up to themselves (optionally within a sliding window); padding rows
/// attend to themselves so their hidden states stay finite.
pub fn prefill_mask(
    lens: &[usize],
    t0: usize,
    window: Option<usize>,
    dev: &Device,
) -> Result<Tensor> {
    let b = lens.len();
    let mut m = vec![f32::NEG_INFINITY; b * t0 * t0];
    for (i, len) in lens.iter().enumerate() {
        let off = t0 - len;
        for q in 0..t0 {
            for k in 0..t0 {
                let visible = if q < off {
                    k == q
                } else {
                    k >= off && k <= q && window.is_none_or(|w| q - k < w)
                };
                if visible {
                    m[i * t0 * t0 + q * t0 + k] = 0.0;
                }
            }
        }
    }
    Ok(Tensor::from_vec(m, (b, 1, t0, t0), dev)?)
}

/// Element-wise softplus, computed in a numerically stable form.
fn softplus(x: &Tensor) -> Result<Tensor> {
    // log(1+e^x) = max(x,0) + log(1 + e^-|x|)
    let abs = x.abs()?;
    let shifted = (1.0 + abs.neg()?.exp()?)?.log()?;
    Ok((x.maximum(&Tensor::zeros_like(x)?)? + shifted)?)
}

/// L2-normalize along the last dimension (matches the reference kernel).
fn l2norm(x: &Tensor) -> Result<Tensor> {
    let inv = (x.sqr()?.sum_keepdim(D::Minus1)? + 1e-6)?.sqrt()?.recip()?;
    Ok(x.broadcast_mul(&inv)?)
}

/// RMSNorm over the head dim, followed by a SiLU gate (gated RMSNorm).
fn gated_rmsnorm(x: &Tensor, gate: &Tensor, w: &Tensor, eps: f32) -> Result<Tensor> {
    let xf = x.to_dtype(DType::F32)?;
    let var = xf.sqr()?.mean_keepdim(D::Minus1)?;
    let normed = xf.broadcast_div(&(var + eps as f64)?.sqrt()?)?;
    let normed = normed.to_dtype(x.dtype())?;
    let gated = ops::silu(&gate.to_dtype(DType::F32)?)?.to_dtype(x.dtype())?;
    Ok(normed.broadcast_mul(w)?.broadcast_mul(&gated)?)
}

/// Depthwise causal conv over time (kernel taps applied forward, pad k-1, take T).
fn causal_conv(x: &Tensor, w: &Tensor, state: Option<&Tensor>) -> Result<Tensor> {
    let (b, t, c) = x.dims3()?;
    let k = w.dim(1)?;
    let prev = match state {
        Some(s) => s.clone(),
        None => Tensor::zeros((b, k - 1, c), x.dtype(), x.device())?,
    };
    let padded = Tensor::cat(&[&prev, x], 1)?;
    let mut out: Option<Tensor> = None;
    for j in 0..k {
        let tap = w.narrow(1, j, 1)?.t()?.reshape((1, 1, c))?;
        let contrib = padded.narrow(1, j, t)?.broadcast_mul(&tap)?;
        out = Some(match out {
            Some(acc) => (acc + contrib)?,
            None => contrib,
        });
    }
    let out = out.unwrap_or_else(|| padded.narrow(1, 0, t).unwrap_or(padded.clone()));
    Ok(ops::silu(&out)?)
}

/// Gated delta rule, recurrent form (exact, O(T) steps).
/// q,k: (b, v_heads, t, k_dim); v: (b, v_heads, t, v_dim); g,beta: (b, v_heads, t)
fn gated_delta_rule(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: Option<&Tensor>,
) -> Result<(Tensor, Tensor)> {
    let (b, hv, t, dk) = k.dims4()?;
    let dv = v.dim(3)?;
    let mut s = match state {
        Some(st) => st.clone(),
        None => Tensor::zeros((b, hv, dk, dv), DType::F32, v.device())?,
    };
    let mut outs: Vec<Tensor> = Vec::with_capacity(t);
    for i in 0..t {
        let q_t = q.narrow(2, i, 1)?.squeeze(2)?; // (b,hv,dk)
        let k_t = k.narrow(2, i, 1)?.squeeze(2)?;
        let v_t = v.narrow(2, i, 1)?.squeeze(2)?;
        let decay = g
            .narrow(2, i, 1)?
            .squeeze(2)?
            .exp()?
            .unsqueeze(2)?
            .unsqueeze(3)?;
        let beta_t = beta.narrow(2, i, 1)?.squeeze(2)?.unsqueeze(2)?;
        s = s.broadcast_mul(&decay)?;
        let kv = s.broadcast_mul(&k_t.unsqueeze(3)?)?.sum(2)?; // (b,hv,dv)
        let delta = (v_t - kv)?.broadcast_mul(&beta_t)?;
        s = (s + k_t.unsqueeze(3)?.broadcast_mul(&delta.unsqueeze(2)?)?)?;
        let o = s.broadcast_mul(&q_t.unsqueeze(3)?)?.sum(2)?; // (b,hv,dv)
        outs.push(o.unsqueeze(2)?);
    }
    let out = Tensor::cat(&outs, 2)?;
    Ok((out, s))
}

/// Rotary embeddings applied to the first `rd` dims of each head only.
fn rope_partial(q: &Tensor, cos: &Tensor, sin: &Tensor, rd: usize) -> Result<Tensor> {
    let hd = q.dim(D::Minus1)?;
    if rd >= hd {
        return Ok(candle_nn::rotary_emb::rope(q, cos, sin)?);
    }
    let head = q.narrow(D::Minus1, 0, rd)?.contiguous()?;
    let tail = q.narrow(D::Minus1, rd, hd - rd)?.contiguous()?;
    let rotated = candle_nn::rotary_emb::rope(&head, cos, sin)?;
    Ok(Tensor::cat(&[rotated, tail], D::Minus1)?)
}

/// repeat_interleave over the head dimension.
fn repeat_heads(x: &Tensor, rep: usize) -> Result<Tensor> {
    if rep == 1 {
        return Ok(x.clone());
    }
    let (b, h, t, d) = x.dims4()?;
    Ok(x.unsqueeze(2)?
        .repeat((1, 1, rep, 1, 1))?
        .reshape((b, h * rep, t, d))?)
}

/// Scatter a block output (b,t,H) back into `hc` residual streams (b,t,hc*H).
fn inject_streams(out: &Tensor, inj: &Tensor, hc: usize, hidden: usize) -> Result<Tensor> {
    let (b, t, _) = out.dims3()?;
    Ok(out
        .unsqueeze(2)?
        .broadcast_mul(&inj.unsqueeze(3)?)?
        .reshape((b, t, hc * hidden))?)
}

/// Rotary applied to a single head vector (HF rotate_half convention).
fn rope_host(v: &[f32], cos: &[f32], sin: &[f32], rd: usize) -> Vec<f32> {
    let half = rd / 2;
    let mut out = v.to_vec();
    for i in 0..half {
        let (x1, x2) = (v[i], v[i + half]);
        out[i] = x1 * cos[i] - x2 * sin[i];
        out[i + half] = x2 * cos[i] + x1 * sin[i];
    }
    out
}

/// RMSNorm over `hd` with a `(1 + w)` scale, on the host.
fn rms_host(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (mean + eps).sqrt();
    x.iter().zip(w).map(|(v, w)| v * inv * (1.0 + w)).collect()
}

fn last_row(x: &Tensor) -> Result<Tensor> {
    let t = x.dim(1)?;
    Ok(x.narrow(1, t - 1, 1)?.squeeze(1)?.contiguous()?)
}

/// GQA: repeat each KV head so it can attend against `nh` query heads.
fn repeat_kv(x: &Tensor, rep: usize) -> Result<Tensor> {
    if rep == 1 {
        return Ok(x.clone());
    }
    let (b, nkv, t, hd) = x.dims4()?;
    Ok(x.unsqueeze(2)?
        .repeat((1, 1, rep, 1, 1))?
        .reshape((b, nkv * rep, t, hd))?)
}

fn activate(x: &Tensor, act: Act) -> Result<Tensor> {
    Ok(match act {
        Act::Silu => ops::silu(x)?,
        Act::GeluTanh => x.gelu()?,
        Act::GeluErf => x.gelu_erf()?,
    })
}

fn rope_inv_freq(base: f64, hd: usize, scaling: Option<&serde_json::Value>) -> Vec<f64> {
    let mut inv = (0..hd / 2)
        .map(|i| 1.0 / base.powf(2.0 * i as f64 / hd as f64))
        .collect::<Vec<f64>>();

    let Some(scaling) = scaling else {
        return inv;
    };
    let kind = scaling
        .get("rope_type")
        .or_else(|| scaling.get("type"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    match kind {
        "linear" => {
            let factor = scaling
                .get("factor")
                .and_then(|v| v.as_f64())
                .unwrap_or(1.0);
            for f in inv.iter_mut() {
                *f /= factor;
            }
        }
        // Llama 3 piecewise rescaling of low-frequency dimensions.
        "llama3" => {
            let get = |k: &str| scaling.get(k).and_then(|v| v.as_f64()).unwrap_or(1.0);
            let factor = get("factor");
            let low = get("low_freq_factor");
            let high = get("high_freq_factor");
            let orig = get("original_max_position_embeddings");
            for f in inv.iter_mut() {
                let wavelen = 2.0 * std::f64::consts::PI / *f;
                let low_wavelen = orig / low;
                let high_wavelen = orig / high;
                if wavelen > low_wavelen {
                    *f /= factor;
                } else if wavelen >= high_wavelen {
                    let smooth = (orig / wavelen - low) / (high - low);
                    *f = (1.0 - smooth) * (*f / factor) + smooth * *f;
                }
            }
        }
        "" => {}
        other => eprintln!("warning: unsupported rope scaling '{other}', using unscaled RoPE"),
    }
    inv
}

fn rope_table(inv: &[f64], max_seq: usize, dev: &Device, dtype: DType) -> Result<(Tensor, Tensor)> {
    let mut cos = vec![0f32; max_seq * inv.len()];
    let mut sin = vec![0f32; max_seq * inv.len()];
    for pos in 0..max_seq {
        for (i, f) in inv.iter().enumerate() {
            let a = pos as f64 * f;
            cos[pos * inv.len() + i] = a.cos() as f32;
            sin[pos * inv.len() + i] = a.sin() as f32;
        }
    }
    let shape = (max_seq, inv.len());
    // Tables must match the weight dtype: candle's rope kernel rejects mixed
    // dtypes, which only shows up once weights are bf16/f16 (CUDA/Metal).
    Ok((
        Tensor::from_vec(cos, shape, dev)?.to_dtype(dtype)?,
        Tensor::from_vec(sin, shape, dev)?.to_dtype(dtype)?,
    ))
}

/// Dense checkpoints use `model.layers.*`; multimodal wrappers (Gemma 3) use
/// `model.language_model.layers.*`.
pub fn layer_prefix(vb: &VarBuilder) -> &'static str {
    // Detect on the embedding: every stack has one, while per-layer norms vary by
    // architecture (Qwen4-Exp normalises inside the hyper-connection mixer).
    if vb.contains_tensor("model.embed_tokens.weight") {
        "model"
    } else {
        "model.language_model"
    }
}

/// The ablated replacement for a checkpoint tensor, if Mammon modified it.
pub fn ablated_tensor(w: &Weights, name: &str) -> Option<W> {
    let layer: usize = name
        .split(".layers.")
        .nth(1)?
        .split('.')
        .next()?
        .parse()
        .ok()?;
    let l = w.layers.get(layer)?;
    if name.ends_with("self_attn.o_proj.weight") {
        return l.o.clone();
    }
    // Dense MLP.
    if name.ends_with("down_proj.weight") && !name.contains("experts") {
        return l.ffn.down.clone();
    }
    // Always-on shared expert.
    if name.contains("shared_expert") && name.ends_with("down_proj.weight") {
        return l.ffn.shared.as_ref().map(|e| e.down.clone());
    }
    if l.ffn.experts.is_empty() {
        return None;
    }
    // Fused expert stack (Qwen3-MoE): re-assemble the 3-D tensor.
    if name.ends_with("experts.down_proj") {
        let parts: Vec<Tensor> = l
            .ffn
            .experts
            .iter()
            .filter_map(|e| e.down.to_f32().ok())
            .collect();
        return Tensor::stack(&parts, 0).ok().map(W::Dense);
    }
    // One module per expert (Mixtral / Qwen2-MoE).
    let mut it = name.split(".experts.").nth(1)?.split('.');
    let expert: usize = it.next()?.parse().ok()?;
    if it.next()?.contains("down") || name.ends_with("w2.weight") {
        return l.ffn.experts.get(expert).map(|e| e.down.clone());
    }
    None
}

impl Model {
    pub fn new(cfg: Config, dev: Device, dtype: DType, max_seq: usize) -> Result<Self> {
        // Tables cover only the rotary part of each head (partial RoPE models
        // rotate a fraction of the head dims).
        let rdim = cfg.rotary_dim();
        let (cos, sin) = rope_table(
            &rope_inv_freq(cfg.rope_theta(), rdim, cfg.rope_scaling.as_ref()),
            max_seq,
            &dev,
            dtype,
        )?;
        let (local_cos, local_sin) = rope_table(
            &rope_inv_freq(cfg.local_rope_theta(), rdim, None),
            max_seq,
            &dev,
            dtype,
        )?;
        Ok(Self {
            cfg,
            dev,
            cos,
            sin,
            local_cos,
            local_sin,
        })
    }

    pub fn max_seq(&self) -> usize {
        self.cos.dim(0).unwrap_or(0)
    }

    /// Longest sequence Mammon will run. Capped at the sliding-attention window
    /// when the model has one, so every position sees the same context the model
    /// would (no windowed masks needed below this length).
    pub fn seq_limit(&self) -> usize {
        self.cfg
            .window()
            .map(|w| w.max(2))
            .unwrap_or(usize::MAX)
            .min(self.max_seq())
    }

    pub fn load(&self, vb: &VarBuilder) -> Result<Weights> {
        let c = &self.cfg;
        let h = c.hidden_size;
        let hd = c.hd();
        let nh = c.num_attention_heads;
        let nkv = c.nkv();
        let inter = c.intermediate_size;
        let vocab = c.vocab_size.unwrap_or(0);
        if vocab == 0 {
            bail!("config.json has no vocab_size");
        }

        let prefix = layer_prefix(vb);
        let embed = linear(vb, &format!("{prefix}.embed_tokens.weight"), (vocab, h))?;
        let mut layers = Vec::with_capacity(c.num_hidden_layers);
        let hc = |name: &str| -> Result<Hc> {
            Ok(Hc {
                norm: any_linear(vb, &format!("{name}.hc_norm.weight"))?,
                mix_down: W::Dense(any_linear(
                    vb,
                    &format!("{name}.input_mix_weight_down.weight"),
                )?),
                mix_up: W::Dense(any_linear(
                    vb,
                    &format!("{name}.input_mix_weight_up.weight"),
                )?),
                inject: vb
                    .contains_tensor(&format!("{name}.block_inject_weight.weight"))
                    .then(|| any_linear(vb, &format!("{name}.block_inject_weight.weight")))
                    .transpose()?
                    .map(W::Dense),
            })
        };
        for i in 0..c.num_hidden_layers {
            let p = format!("{prefix}.layers.{i}");
            let w = |n: &str| format!("{p}.{n}");
            let ffn = load_ffn(vb, c, &w, inter)?;
            // Hybrid stacks: linear-attention layers carry `linear_attn.*` and no
            // q/k/v/o; full-attention layers may fuse the output gate into q_proj.
            let linear_layer = c.is_linear_layer(i);
            let q_out = nh * hd * if c.attn_q_gate() { 2 } else { 1 };
            let lin = if linear_layer {
                Some(LinearAttn {
                    qkv: W::Dense(any_linear(vb, &w("linear_attn.in_proj_qkv.weight"))?),
                    z: W::Dense(any_linear(vb, &w("linear_attn.in_proj_z.weight"))?),
                    a: W::Dense(any_linear(vb, &w("linear_attn.in_proj_a.weight"))?),
                    b: W::Dense(any_linear(vb, &w("linear_attn.in_proj_b.weight"))?),
                    conv: {
                        let t = any_linear(vb, &w("linear_attn.conv1d.weight"))?;
                        let (ch, _, k) = t.dims3()?;
                        t.reshape((ch, k))?.contiguous()?
                    },
                    a_log: any_linear(vb, &w("linear_attn.A_log"))?,
                    dt_bias: any_linear(vb, &w("linear_attn.dt_bias"))?,
                    norm: any_linear(vb, &w("linear_attn.norm.weight"))?,
                    out: W::Dense(any_linear(vb, &w("linear_attn.out_proj.weight"))?),
                })
            } else {
                None
            };
            let (q, k, v, o) = if linear_layer {
                (None, None, None, None)
            } else {
                (
                    Some(W::Dense(linear(
                        vb,
                        &w("self_attn.q_proj.weight"),
                        (q_out, h),
                    )?)),
                    Some(W::Dense(linear(
                        vb,
                        &w("self_attn.k_proj.weight"),
                        (nkv * hd, h),
                    )?)),
                    Some(W::Dense(linear(
                        vb,
                        &w("self_attn.v_proj.weight"),
                        (nkv * hd, h),
                    )?)),
                    Some(W::Dense(linear(
                        vb,
                        &w("self_attn.o_proj.weight"),
                        (h, nh * hd),
                    )?)),
                )
            };
            layers.push(Layer {
                ln1: optional(vb, &w("input_layernorm.weight"), h)?,
                ln2: optional(vb, &w("post_attention_layernorm.weight"), h)?,
                ln3: optional(vb, &w("pre_feedforward_layernorm.weight"), h)?,
                ln4: optional(vb, &w("post_feedforward_layernorm.weight"), h)?,
                q,
                k,
                v,
                o,
                qb: optional(vb, &w("self_attn.q_proj.bias"), q_out)?,
                kb: optional(vb, &w("self_attn.k_proj.bias"), nkv * hd)?,
                vb: optional(vb, &w("self_attn.v_proj.bias"), nkv * hd)?,
                q_norm: optional(vb, &w("self_attn.q_norm.weight"), hd)?,
                k_norm: optional(vb, &w("self_attn.k_norm.weight"), hd)?,
                ffn,
                hc_attn: if c.is_hyper() {
                    Some(hc(&w("attn_hyper_connection"))?)
                } else {
                    None
                },
                hc_mlp: if c.is_hyper() {
                    Some(hc(&w("mlp_hyper_connection"))?)
                } else {
                    None
                },
                ple: c
                    .ple_layer_ids
                    .as_ref()
                    .and_then(|ids| ids.iter().position(|idx| *idx == i + 1))
                    .map(|pos| {
                        load_ple(
                            c,
                            &w,
                            &|n| Ok(W::Dense(any_linear(vb, n)?)),
                            &|n| any_linear(vb, n),
                            pos,
                        )
                    })
                    .transpose()?,
                // only full-attention layers carry the indexer
                indexer: if c.indexer_n_heads.is_some() && !linear_layer {
                    Some(Indexer {
                        qk_proj: W::Dense(any_linear(
                            vb,
                            &w("self_attn.indexer.index_qk_proj.weight"),
                        )?),
                        q_norm: any_linear(vb, &w("self_attn.indexer.q_layernorm.weight"))?,
                        k_norm: any_linear(vb, &w("self_attn.indexer.k_layernorm.weight"))?,
                    })
                } else {
                    None
                },
                layer_scalar: optional(vb, &w("layer_scalar"), 1)?,
                lin,
            });
        }
        let norm = optional(vb, &format!("{prefix}.norm.weight"), h)?;
        let lm_head = if vb.contains_tensor("lm_head.weight") {
            Some(W::Dense(linear(vb, "lm_head.weight", (vocab, h))?))
        } else {
            None
        };
        Ok(Weights {
            embed,
            layers,
            norm,
            hc_out: if c.is_hyper() {
                Some(hc(&format!("{prefix}.hyper_connection_mixer"))?)
            } else {
                None
            },
            lm_head,
        })
    }

    fn norm(&self, x: &Tensor, w: &Tensor) -> Result<Tensor> {
        // Gemma and Qwen 3.5/3.6 normalize with (1 + weight).
        if self.cfg.norm_1p() {
            Ok(ops::rms_norm(x, &w.affine(1.0, 1.0)?, self.cfg.eps())?)
        } else {
            Ok(ops::rms_norm(x, w, self.cfg.eps())?)
        }
    }

    pub fn forward(
        &self,
        w: &Weights,
        ids: &Tensor,
        cache: &mut Option<Cache>,
        mask: Option<&Tensor>,
        capture: bool,
    ) -> Result<(Tensor, Vec<Tensor>)> {
        let (b, t) = ids.dims2()?;
        let past = cache.as_ref().map(|c| c.len).unwrap_or(0);
        if past + t > self.seq_limit() {
            bail!(
                "sequence of {} tokens exceeds the supported {} tokens",
                past + t,
                self.seq_limit()
            );
        }
        let cos = self.cos.narrow(0, past, t)?.contiguous()?;
        let sin = self.sin.narrow(0, past, t)?.contiguous()?;
        let local_cos = self.local_cos.narrow(0, past, t)?.contiguous()?;
        let local_sin = self.local_sin.narrow(0, past, t)?.contiguous()?;

        let x_pre =
            w.embed
                .index_select(&ids.flatten_all()?, 0)?
                .reshape((b, t, self.cfg.hidden_size))?;
        // Activation dtype is set by the weights: quantized matmuls produce f32
        // even when the model dtype is bf16, so rope/mask follow it at runtime.
        let act_dtype = x_pre.dtype();
        let mask = match mask {
            Some(m) => Some(m.to_dtype(act_dtype)?),
            None => None,
        };
        let cos = cos.to_dtype(act_dtype)?;
        let sin = sin.to_dtype(act_dtype)?;
        let local_cos = local_cos.to_dtype(act_dtype)?;
        let local_sin = local_sin.to_dtype(act_dtype)?;

        let cfg = &self.cfg;
        let act = cfg.act();
        let hyper = cfg.is_hyper();

        let mut x = x_pre;
        if cfg.is_gemma() {
            // Gemma scales embeddings by sqrt(hidden_size) before the first block.
            x = x.affine((cfg.hidden_size as f64).sqrt(), 0.0)?;
        }
        if cfg.is_hyper() {
            // Hyper-connections start as `hc_count` identical copies of the embedding.
            let tiles: Vec<&Tensor> = vec![&x; cfg.hc_count()];
            x = Tensor::cat(&tiles, D::Minus1)?;
        }
        let mut residuals = Vec::with_capacity(cfg.num_hidden_layers + 1);
        if capture {
            residuals.push(
                last_row(&x)?
                    .to_dtype(DType::F32)?
                    .to_device(&Device::Cpu)?,
            );
        }

        let mut new_cache = Cache {
            k: Vec::with_capacity(cfg.num_hidden_layers),
            v: Vec::with_capacity(cfg.num_hidden_layers),
            len: past + t,
            lin_conv: Vec::with_capacity(cfg.num_hidden_layers),
            lin_state: Vec::with_capacity(cfg.num_hidden_layers),
            ple_conv: Vec::with_capacity(cfg.num_hidden_layers),
            ple_ids: Vec::with_capacity(cfg.num_hidden_layers),
        };

        for (i, l) in w.layers.iter().enumerate() {
            let (cos, sin) = if cfg.is_local_layer(i) {
                (&local_cos, &local_sin)
            } else {
                (&cos, &sin)
            };
            if let Some(ple) = &l.ple {
                x = (&x + &self.ple_forward(ple, &x, ids, i, cache.as_ref(), &mut new_cache)?)?;
            }
            let residual = x.clone();
            let (block_in, inj) = match (hyper, &l.hc_attn) {
                (true, Some(hc)) => self.hc_apply(hc, &x)?,
                _ => (x.clone(), None),
            };
            let h = match (&l.ln1, inj.is_some()) {
                // Qwen4: the hyper-connection mixer hands over a normalised input.
                (_, true) => block_in.clone(),
                (Some(w), false) => self.norm(&block_in, w)?,
                (None, false) => block_in.clone(),
            };

            let mixer = match &l.lin {
                Some(lin) => {
                    self.linear_attention(lin, &h, b, t, i, cache.as_ref(), &mut new_cache)?
                }
                None => self.full_attention(
                    l,
                    &h,
                    b,
                    t,
                    i,
                    cos,
                    sin,
                    &mask,
                    cache.as_ref(),
                    &mut new_cache,
                )?,
            };
            x = self.hc_block_add(&residual, &mixer, &inj)?;

            let residual = x.clone();
            let (block_in, inj) = match (hyper, &l.hc_mlp) {
                (true, Some(hc)) => self.hc_apply(hc, &x)?,
                _ => (x.clone(), None),
            };
            let pre = if l.ln3.is_some() {
                l.ln3.as_ref()
            } else {
                l.ln2.as_ref()
            };
            let h2 = match (pre, inj.is_some()) {
                (_, true) => block_in.clone(),
                (Some(p), false) => self.norm(&block_in, p)?,
                (None, false) => block_in.clone(),
            };
            let mut ff = self.ffn(l, &h2, act)?;
            if let (true, Some(post)) = (l.ln3.is_some(), &l.ln4) {
                ff = self.norm(&ff, post)?;
            }
            x = self.hc_block_add(&residual, &ff, &inj)?;
            if let Some(s) = &l.layer_scalar {
                x = x.broadcast_mul(s)?;
            }

            if capture {
                residuals.push(
                    last_row(&x)?
                        .to_dtype(DType::F32)?
                        .to_device(&Device::Cpu)?,
                );
            }
            let _ = &new_cache;
        }

        *cache = Some(new_cache);

        // Qwen4-Exp mixes the hyper-connection streams back to hidden_size here;
        // the mixer carries its own norm, so `model.norm` is not applied.
        let hf_out = match (&w.hc_out, cfg.is_hyper()) {
            (Some(hc), true) => {
                let (mixed, _) = self.hc_apply(hc, &x)?;
                last_row(&mixed)?
            }
            _ => match &w.norm {
                Some(n) => self.norm(&last_row(&x)?, n)?,
                None => last_row(&x)?,
            },
        };
        let logits = match &w.lm_head {
            Some(head) => head.mm(&hf_out)?,
            None => hf_out.matmul(&w.embed.t()?)?,
        };
        let logits = match self.cfg.final_logit_softcapping {
            // Gemma 2 caps the output logits too.
            Some(cap) => logits
                .affine(1.0 / cap, 0.0)?
                .tanh()?
                .affine(cap, 0.0)?
                .contiguous()?,
            None => logits.contiguous()?,
        };
        Ok((logits, residuals))
    }

    #[allow(clippy::too_many_arguments)]
    /// RMSNorm applied per residual stream, then scaled by `(1 + weight)`.
    fn norm_grouped(&self, x: &Tensor, w: &Tensor, group: usize) -> Result<Tensor> {
        let dims = x.dims().to_vec();
        let last = *dims.last().unwrap_or(&0);
        let mut grouped_shape = dims[..dims.len() - 1].to_vec();
        grouped_shape.push(last / group);
        grouped_shape.push(group);
        let grouped = x.reshape(grouped_shape.as_slice())?;
        let rms = grouped.sqr()?.mean_keepdim(D::Minus1)?;
        let normed = grouped.broadcast_div(&(rms + self.cfg.eps() as f64)?.sqrt()?)?;
        let mut flat_shape = dims[..dims.len() - 1].to_vec();
        flat_shape.push(last);
        let normed = normed.reshape(flat_shape.as_slice())?;
        Ok(normed.broadcast_mul(&(w.affine(1.0, 1.0))?)?)
    }

    /// Hyper-connection: mix `hc_count` residual streams into one block input and
    /// return the per-stream injection weights for the block's output.
    fn hc_apply(&self, hc: &Hc, x: &Tensor) -> Result<(Tensor, Option<Tensor>)> {
        let hc_count = self.cfg.hc_count();
        let (b, t, _) = x.dims3()?;
        let normed = self.norm_grouped(x, &hc.norm, self.cfg.hidden_size)?;
        let low = hc
            .mix_down
            .mm(&normed)?
            .affine(1.0 / hc_count as f64, 0.0)?;
        let mixed_w = ops::sigmoid(&hc.mix_up.mm(&ops::silu(&low)?)?)?;
        let mixed_w = mixed_w.reshape((b, t, hc_count, self.cfg.hidden_size))?;
        let streams = normed.reshape((b, t, hc_count, self.cfg.hidden_size))?;
        let mixed = mixed_w.broadcast_mul(&streams)?.mean(2)?;
        let inject = match &hc.inject {
            Some(w) => {
                let l = w.mm(&normed)?.affine(1.0 / hc_count as f64, 0.0)?;
                Some(ops::sigmoid(&l)?.affine(2.0, 0.0)?)
            }
            None => None,
        };
        Ok((mixed, inject))
    }

    /// Add a block output back into the residual, scattering it across streams
    /// when hyper-connections are active.
    fn hc_block_add(
        &self,
        residual: &Tensor,
        out: &Tensor,
        inj: &Option<Tensor>,
    ) -> Result<Tensor> {
        match inj {
            Some(i) => {
                Ok((residual
                    + &inject_streams(out, i, self.cfg.hc_count(), self.cfg.hidden_size)?)?)
            }
            None => Ok((residual + out)?),
        }
    }

    /// Per-layer n-gram embedding (Qwen4-Exp PLE): hashed n-grams gated against the
    /// current streams, plus a dilated depthwise conv for local context.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::needless_range_loop)] // one index addresses several parallel arrays
    fn ple_forward(
        &self,
        ple: &Ple,
        x: &Tensor,
        ids: &Tensor,
        i: usize,
        prev: Option<&Cache>,
        new: &mut Cache,
    ) -> Result<Tensor> {
        let cfg = &self.cfg;
        let (hc, hid) = (cfg.hc_count(), cfg.hidden_size);
        let (n, hpn) = (cfg.ngram_size(), cfg.heads_per_ngram());
        let nheads = (n - 1) * hpn;
        let eos = cfg.eos_id() as u32;
        let ctx_len = n - 1;
        let ksize = cfg.ple_conv_kernel_size.unwrap_or(4);
        let (b, t, _) = x.dims3()?;
        let cpu = Device::Cpu;

        // Token history: previous window (eos-filled) followed by these tokens.
        let cur = ids
            .to_dtype(DType::U32)?
            .to_device(&cpu)?
            .to_vec2::<u32>()?;
        let prev_ids: Vec<Vec<u32>> = match prev.and_then(|c| c.ple_ids.get(i)) {
            Some(st) => st.to_vec2::<u32>()?,
            None => vec![vec![eos; ctx_len]; b],
        };
        let mut history: Vec<Vec<u32>> = Vec::with_capacity(b);
        for bi in 0..b {
            let mut row = prev_ids[bi].clone();
            row.extend_from_slice(&cur[bi]);
            history.push(row);
        }
        let hist_len = history[0].len();
        new.ple_ids.push(
            Tensor::from_vec(
                history.iter().flatten().copied().collect::<Vec<u32>>(),
                (b, hist_len),
                &cpu,
            )?
            .narrow(1, hist_len - ctx_len, ctx_len)?
            .contiguous()?,
        );

        // Shift each position back by `shift`, resetting at EOS boundaries.
        let shifted = |shift: usize| -> Vec<Vec<u32>> {
            history
                .iter()
                .map(|row| {
                    let mut pos_eos: Vec<i64> = row
                        .iter()
                        .enumerate()
                        .map(|(p, v)| if *v == eos { p as i64 } else { -1 })
                        .collect();
                    let mut running = -1i64;
                    for v in pos_eos.iter_mut() {
                        running = running.max(*v);
                        *v = running;
                    }
                    let mut prev_eos = vec![-1i64];
                    prev_eos.extend_from_slice(&pos_eos[..pos_eos.len().saturating_sub(1)]);
                    (0..row.len())
                        .map(|p| {
                            let source = p as i64 - shift as i64;
                            let in_segment = p as i64 - (prev_eos[p] + 1);
                            if source >= 0 && in_segment >= shift as i64 {
                                row[source as usize]
                            } else {
                                eos
                            }
                        })
                        .collect()
                })
                .collect()
        };
        let mut shifted_rows: Vec<Vec<Vec<u32>>> = Vec::with_capacity(n);
        for shift in 0..n {
            shifted_rows.push(if shift == 0 {
                history.clone()
            } else {
                shifted(shift)
            });
        }

        // Hashed n-gram ids: XOR of shifted tokens times per-position multipliers.
        // the table width is already the per-head dim; the lookup yields nheads*head_dim
        let head_dim = ple.embedding.dim(1)?;
        let mut flat_ids: Vec<u32> = Vec::with_capacity(b * t * nheads);
        for bi in 0..b {
            for tp in (hist_len - t)..hist_len {
                for ngram in 2..=n {
                    let start = (ngram - 2) * hpn;
                    for head in start..(start + hpn) {
                        let mut mixed = 0u64;
                        for pos in 0..ngram {
                            let tok = shifted_rows[pos][bi][tp] as u64;
                            let v = tok.wrapping_mul(ple.multipliers[pos]);
                            mixed = if pos == 0 { v } else { mixed ^ v };
                        }
                        let id = mixed % ple.head_vocab[head] + ple.head_offsets[head];
                        flat_ids.push(id as u32);
                    }
                }
            }
        }
        let idx = Tensor::from_vec(flat_ids, (b * t * nheads,), x.device())?;
        let ple_dim = cfg.ple_embed_dim.unwrap_or(nheads * head_dim);
        let emb = if head_dim == ple_dim {
            // GGUF layout: one fused table whose rows are already ple_embed_dim wide;
            // the per-head hits are summed (llama.cpp's build_ple feeds ple_key/
            // ple_value directly, so the n-gram embedding has that width).
            ple.embedding
                .index_select(&idx, 0)?
                .reshape((b, t, nheads, ple_dim))?
                .sum(2)?
        } else {
            // Hugging Face layout: one row per (head, word) of head_dim each.
            ple.embedding
                .index_select(&idx, 0)?
                .reshape((b, t, nheads * head_dim))?
        };

        let key = self.norm_grouped(&ple.key_proj.mm(&emb)?, &ple.norm_key, hid)?;
        let value = ple.value_proj.mm(&emb)?;
        let query = self.norm_grouped(x, &ple.norm_query, hid)?;
        let (bb, tt) = (b, t);
        let key = key.reshape((bb, tt, hc, hid))?;
        let query = query.reshape((bb, tt, hc, hid))?;
        let gate = key
            .broadcast_mul(&query)?
            .sum(D::Minus1)?
            .affine(1.0 / (hid as f64).sqrt(), 0.0)?; // (b,t,hc)
        let mag = gate
            .abs()?
            .maximum(&Tensor::full(1e-6f32, gate.shape(), gate.device())?.to_dtype(gate.dtype())?)?
            .sqrt()?;
        let gate = mag.broadcast_mul(&gate.sign()?.to_dtype(gate.dtype())?)?;
        let gated = ops::sigmoid(&gate)?
            .unsqueeze(3)?
            .broadcast_mul(&value.unsqueeze(2)?)?
            .reshape((bb, tt, hc * hid))?;
        let normed = self.norm_grouped(&gated, &ple.norm_conv, hid)?;

        // Dilated depthwise causal conv over the injected features.
        let lag = (ksize - 1) * n;
        let prev_c = match prev.and_then(|c| c.ple_conv.get(i)) {
            Some(st) => st.clone(),
            None => Tensor::zeros((bb, lag, hc * hid), normed.dtype(), normed.device())?,
        };
        let padded = Tensor::cat(&[&prev_c, &normed], 1)?;
        let total = padded.dim(1)?;
        new.ple_conv
            .push(padded.narrow(1, total - lag, lag)?.contiguous()?);
        let mut conv_out: Option<Tensor> = None;
        for j in 0..ksize {
            let tap = ple.conv.narrow(1, j, 1)?.reshape((1, 1, hc * hid))?;
            let contrib = padded.narrow(1, j * n, tt)?.broadcast_mul(&tap)?;
            conv_out = Some(match conv_out {
                Some(acc) => (acc + contrib)?,
                None => contrib,
            });
        }
        let conv_out = ops::silu(&conv_out.context("empty ple conv")?)?;
        Ok((gated + conv_out)?)
    }

    /// QSA: additive mask (0 selected, -inf otherwise) for the token budget.
    ///
    /// Computed on the host: the selection is a per-query top-k over pooled key
    /// blocks, which is exact this way and cheap at prompt lengths.
    #[allow(clippy::too_many_arguments)]
    fn qsa_mask(
        &self,
        ix: &Indexer,
        h: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: &Option<Tensor>,
        b: usize,
        t: usize,
    ) -> Result<Tensor> {
        let cfg = &self.cfg;
        let ni = cfg.indexer_n_heads.unwrap_or(1);
        let hd = cfg.indexer_head_dim.unwrap_or(cfg.rotary_dim());
        let rd = cfg.rotary_dim();
        // llama.cpp ropes the indexer with the layer's n_rot, i.e. only the first
        // `rotary_dim` dims of each indexer head, which may be narrower than the head.
        if rd > hd || !rd.is_multiple_of(2) {
            bail!("rotary dim {rd} must be even and no larger than the indexer head dim {hd}");
        }
        if cfg.indexer_kv_heads.unwrap_or(1) != 1 {
            bail!("only single-key-head QSA indexers are implemented");
        }
        let cr = cfg.indexer_compress_ratio.unwrap_or(1).max(1);
        let block_topk = cfg.indexer_budget.unwrap_or(0) / cr;
        let dev = h.device();
        let cpu = Device::Cpu;

        let qk = ix.qk_proj.mm(h)?;
        let q = ix.q_norm_applied(&qk, ni, hd, self.cfg.eps())?;
        let q_host = q.to_dtype(DType::F32)?.to_device(&cpu)?.to_vec3::<f32>()?;
        let keys = qk.narrow(D::Minus1, ni * hd, hd)?;
        let keys_host = keys
            .to_dtype(DType::F32)?
            .to_device(&cpu)?
            .to_vec3::<f32>()?;
        let cos_host = cos
            .to_dtype(DType::F32)?
            .to_device(&cpu)?
            .to_vec2::<f32>()?;
        let sin_host = sin
            .to_dtype(DType::F32)?
            .to_device(&cpu)?
            .to_vec2::<f32>()?;
        let kw = ix
            .k_norm
            .to_dtype(DType::F32)?
            .to_device(&cpu)?
            .to_vec1::<f32>()?;
        let kv_len = keys_host[0].len();
        let visible = match mask {
            Some(m) => Some(
                m.squeeze(1)?
                    .to_dtype(DType::F32)?
                    .to_device(&cpu)?
                    .to_vec3::<f32>()?,
            ),
            None => None,
        };

        let neg = f32::NEG_INFINITY;
        let mut out = vec![neg; b * t * kv_len];
        let scale = (hd as f32).sqrt();
        for bi in 0..b {
            for qi in 0..t {
                // positions this query may attend to under the causal/pad mask
                let vis: Vec<usize> = match &visible {
                    Some(v) => (0..kv_len).filter(|k| v[bi][qi][*k] == 0.0).collect(),
                    None => (0..=qi).collect(),
                };
                let full = vis.len() / cr;
                let mut selected: Vec<usize> = Vec::new();
                if full > 0 && block_topk > 0 {
                    let mut scores: Vec<(f32, usize)> = Vec::with_capacity(full);
                    for blk in 0..full {
                        let idx = &vis[blk * cr..(blk + 1) * cr];
                        // pooled raw keys, then k-norm and rope at the block start
                        let mut pooled = vec![0f32; hd];
                        for i in idx {
                            for (d, p) in pooled.iter_mut().enumerate() {
                                *p += keys_host[bi][*i][d] / cr as f32;
                            }
                        }
                        let pooled = rms_host(&pooled, &kw, self.cfg.eps());
                        let pos = idx[0];
                        let bkey = rope_host(&pooled, &cos_host[pos], &sin_host[pos], rd);
                        let mut score = 0f32;
                        for head in 0..ni {
                            let qh = &q_host[bi][qi][head * hd..(head + 1) * hd];
                            let qr = rope_host(qh, &cos_host[qi], &sin_host[qi], rd);
                            let dot: f32 = qr.iter().zip(&bkey).map(|(a, b2)| a * b2).sum();
                            score += dot.max(0.0);
                        }
                        scores.push((score / scale, blk));
                    }
                    // top-k blocks by score
                    scores
                        .sort_by(|a, c| c.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                    for (_, blk) in scores.iter().take(block_topk.min(full)) {
                        selected.extend_from_slice(&vis[blk * cr..(blk + 1) * cr]);
                    }
                }
                // trailing tokens that do not fill a complete block are always kept
                selected.extend_from_slice(&vis[full * cr..]);
                for k in selected {
                    out[bi * t * kv_len + qi * kv_len + k] = 0.0;
                }
            }
        }
        Ok(Tensor::from_vec(out, (b, 1, t, kv_len), dev)?.to_dtype(h.dtype())?)
    }

    #[allow(clippy::too_many_arguments)]
    fn full_attention(
        &self,
        l: &Layer,
        h: &Tensor,
        b: usize,
        t: usize,
        i: usize,
        cos: &Tensor,
        sin: &Tensor,
        mask: &Option<Tensor>,
        prev: Option<&Cache>,
        new: &mut Cache,
    ) -> Result<Tensor> {
        let cfg = &self.cfg;
        let (nh, nkv, hd) = (cfg.num_attention_heads, cfg.nkv(), cfg.hd());
        let scale = cfg.attn_scale();

        // Some architectures fuse the output gate into q_proj (2x head_dim per head).
        let q_w = l.q.as_ref().context("attention layer is missing q_proj")?;
        let q_raw = mat(h, q_w, l.qb.as_ref())?;
        let (q, gate) = if cfg.attn_q_gate() {
            let qg = q_raw.reshape((b, t, nh, 2 * hd))?;
            let q = qg.narrow(3, 0, hd)?.contiguous()?;
            let gate = qg.narrow(3, hd, hd)?.reshape((b, t, nh * hd))?;
            (q, Some(gate))
        } else {
            (q_raw.reshape((b, t, nh, hd))?, None)
        };
        let q = q.transpose(1, 2)?.contiguous()?;
        let k = mat(h, l.k.as_ref().context("missing k_proj")?, l.kb.as_ref())?
            .reshape((b, t, nkv, hd))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = mat(h, l.v.as_ref().context("missing v_proj")?, l.vb.as_ref())?
            .reshape((b, t, nkv, hd))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = match &l.q_norm {
            Some(n) => self.norm(&q, n)?,
            None => q,
        };
        let k = match &l.k_norm {
            Some(n) => self.norm(&k, n)?,
            None => k,
        };

        let rd = cfg.rotary_dim();
        let q = rope_partial(&q, cos, sin, rd)?;
        let k = rope_partial(&k, cos, sin, rd)?;

        let (k_all, v_all) = match prev {
            Some(c) if c.k.len() > i => (
                Tensor::cat(&[&c.k[i], &k], 2)?,
                Tensor::cat(&[&c.v[i], &v], 2)?,
            ),
            _ => (k, v),
        };
        let rep = nh / nkv;
        let k_attn = repeat_kv(&k_all, rep)?;
        let v_attn = repeat_kv(&v_all, rep)?;
        let mut scores = q.matmul(&k_attn.transpose(2, 3)?.contiguous()?)?;
        if scale != 1.0 {
            scores = scores.affine(scale, 0.0)?;
        }
        if let Some(cap) = cfg.attn_logit_softcapping {
            scores = scores.affine(1.0 / cap, 0.0)?.tanh()?.affine(cap, 0.0)?;
        }
        let sel = match &l.indexer {
            Some(ix) => Some(self.qsa_mask(ix, h, cos, sin, mask, b, t)?),
            None => None,
        };
        let combined = match (mask, &sel) {
            (Some(m), Some(s)) => Some((m + s)?),
            (Some(m), None) => Some(m.clone()),
            (None, Some(s)) => Some(s.clone()),
            (None, None) => None,
        };
        let scores = match combined {
            Some(m) => scores.broadcast_add(&m)?,
            None => scores,
        };
        let probs = ops::softmax_last_dim(&scores)?;
        let ctx = probs.matmul(&v_attn)?;
        let mut ctx = ctx
            .transpose(1, 2)?
            .reshape((b, t, nh * hd))?
            .contiguous()?;
        if let Some(g) = gate {
            ctx = ctx.broadcast_mul(&ops::sigmoid(&g)?)?;
        }
        let mut attn = mat(&ctx, l.o.as_ref().context("missing o_proj")?, None)?;
        if let (true, Some(post)) = (l.ln3.is_some(), &l.ln2) {
            attn = self.norm(&attn, post)?;
        }
        new.k.push(k_all);
        new.v.push(v_all);
        Ok(attn)
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_attention(
        &self,
        l: &LinearAttn,
        h: &Tensor,
        b: usize,
        t: usize,
        i: usize,
        prev: Option<&Cache>,
        new: &mut Cache,
    ) -> Result<Tensor> {
        let cfg = &self.cfg;
        let hk = cfg.linear_num_key_heads.unwrap_or(cfg.num_attention_heads);
        let hv = cfg.linear_num_value_heads.unwrap_or(hk);
        let dk = cfg.linear_key_head_dim.unwrap_or(cfg.hd());
        let dv = cfg.linear_value_head_dim.unwrap_or(dk);
        let key_dim = hk * dk;
        let value_dim = hv * dv;

        let qkv = mat(h, &l.qkv, None)?;
        // Sanity: the conv kernel in the checkpoint must match the declared config.
        if let Some(k) = cfg.linear_conv_kernel_dim {
            if l.conv.dim(1)? != k {
                bail!(
                    "conv kernel mismatch: config says {k}, weights have {}",
                    l.conv.dim(1)?
                );
            }
        }
        let conv_state = prev.and_then(|c| c.lin_conv.get(i)).cloned();
        let conv = causal_conv(&qkv, &l.conv, conv_state.as_ref())?;
        let ksz = l.conv.dim(1)?;
        let padded = Tensor::cat(
            &[
                &conv_state.unwrap_or(Tensor::zeros(
                    (b, ksz - 1, qkv.dim(2)?),
                    qkv.dtype(),
                    qkv.device(),
                )?),
                &qkv,
            ],
            1,
        )?;
        let total = padded.dim(1)?;
        new.lin_conv
            .push(padded.narrow(1, total - (ksz - 1), ksz - 1)?.contiguous()?);
        new.k.push(Tensor::zeros((0,), qkv.dtype(), qkv.device())?);
        new.v.push(Tensor::zeros((0,), qkv.dtype(), qkv.device())?);

        let q = conv.narrow(2, 0, key_dim)?;
        let k = conv.narrow(2, key_dim, key_dim)?;
        let v = conv.narrow(2, 2 * key_dim, value_dim)?;
        let q = q.reshape((b, t, hk, dk))?.transpose(1, 2)?.contiguous()?;
        let k = k.reshape((b, t, hk, dk))?.transpose(1, 2)?.contiguous()?;
        let v = v.reshape((b, t, hv, dv))?.transpose(1, 2)?.contiguous()?;

        let z = mat(h, &l.z, None)?
            .reshape((b, t, hv, dv))?
            .transpose(1, 2)?
            .contiguous()?;
        let beta = ops::sigmoid(&mat(h, &l.b, None)?)?
            .transpose(1, 2)?
            .contiguous()?;
        let a = mat(h, &l.a, None)?;
        let g = l
            .a_log
            .exp()?
            .broadcast_mul(&softplus(&a.broadcast_add(&l.dt_bias)?)?)?
            .neg()?
            .transpose(1, 2)?
            .contiguous()?;

        let rep = hv / hk;
        let q = repeat_heads(&q, rep)?;
        let k = repeat_heads(&k, rep)?;
        let q = l2norm(&q)?.affine((dk as f64).powf(-0.5), 0.0)?;
        let k = l2norm(&k)?;

        let state = prev.and_then(|c| c.lin_state.get(i)).cloned();
        let (out, new_state) = gated_delta_rule(&q, &k, &v, &g, &beta, state.as_ref())?;
        new.lin_state.push(new_state);

        let out = gated_rmsnorm(&out, &z, &l.norm, cfg.eps())?;
        let out = out
            .transpose(1, 2)?
            .reshape((b, t, value_dim))?
            .contiguous()?;
        mat(&out, &l.out, None)
    }

    fn ffn(&self, l: &Layer, h: &Tensor, act: Act) -> Result<Tensor> {
        let f = &l.ffn;
        if f.experts.is_empty() {
            let gate = mat(
                h,
                f.gate.as_ref().context("dense MLP gate_proj missing")?,
                None,
            )?;
            let up = mat(h, f.up.as_ref().context("dense MLP up_proj missing")?, None)?;
            let act_v = (activate(&gate, act)? * up)?;
            return mat(
                &act_v,
                f.down.as_ref().context("dense MLP down_proj missing")?,
                None,
            );
        }
        let router = f.router.as_ref().context("MoE router missing")?;
        let (b, t, hidden) = h.dims3()?;
        let flat = h.reshape((b * t, hidden))?;

        let logits = router.mm(&flat)?; // (N, E)
        let probs = ops::softmax_last_dim(&logits)?;
        let k = self.cfg.experts_per_tok().min(f.experts.len());

        // Top-k selection happens on the host: candle's Metal backend has no
        // sort, and the router probabilities are already copied out once per
        // layer to build each expert's token list.
        let router_probs = probs.to_vec2::<f32>()?; // (N, E)
        let mut assignments: Vec<Vec<u32>> = Vec::with_capacity(router_probs.len());
        let mut weights: Vec<Vec<f32>> = Vec::with_capacity(router_probs.len());
        for row in &router_probs {
            let mut idx: Vec<u32> = (0..row.len() as u32).collect();
            idx.sort_by(|a, b| {
                row[*b as usize]
                    .partial_cmp(&row[*a as usize])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            idx.truncate(k);
            // Normalizing the selected probabilities matches both Mixtral and
            // Qwen3-MoE routing.
            let sum: f32 = idx.iter().map(|e| row[*e as usize]).sum();
            let sum = if sum > 0.0 { sum } else { 1.0 };
            weights.push(idx.iter().map(|e| row[*e as usize] / sum).collect());
            assignments.push(idx);
        }

        let dt = flat.dtype();
        let mut out = Tensor::zeros((b * t, hidden), dt, &self.dev)?;
        for (e, expert) in f.experts.iter().enumerate() {
            let mut rows: Vec<u32> = Vec::new();
            let mut ws: Vec<f32> = Vec::new();
            for (n, slots) in assignments.iter().enumerate() {
                for (slot, &choice) in slots.iter().enumerate() {
                    if choice == e as u32 {
                        rows.push(n as u32);
                        ws.push(weights[n][slot]);
                    }
                }
            }
            if rows.is_empty() {
                continue;
            }
            let n = ws.len();
            let rows = Tensor::from_vec(rows, (n,), &self.dev)?;
            let w_e = Tensor::from_vec(ws, (n, 1), &self.dev)?.to_dtype(dt)?;

            let x_e = flat.index_select(&rows, 0)?; // (n, H)
            let gate = mat(&x_e, &expert.gate, None)?;
            let up = mat(&x_e, &expert.up, None)?;
            let act_v = (activate(&gate, act)? * up)?;
            let d = mat(&act_v, &expert.down, None)?;
            out = out.index_add(&rows, &d.broadcast_mul(&w_e)?, 0)?;
        }

        // Always-on shared expert (Qwen2-MoE, DeepSeek): added for every token,
        // optionally scaled by a sigmoid gate.
        if let Some(shared) = &f.shared {
            let gate = mat(&flat, &shared.gate, None)?;
            let up = mat(&flat, &shared.up, None)?;
            let act_v = (activate(&gate, act)? * up)?;
            let mut s = mat(&act_v, &shared.down, None)?;
            if let Some(g) = &f.shared_gate {
                s = s.broadcast_mul(&ops::sigmoid(&mat(&flat, g, None)?)?)?;
            }
            out = (out + s)?;
        }
        Ok(out.reshape((b, t, hidden))?)
    }

    /// Greedy batched generation. Returns the generated token ids per sequence.
    pub fn generate(
        &self,
        w: &Weights,
        prompts: &[Vec<u32>],
        max_new: usize,
        stop: &[u32],
        pad_id: u32,
    ) -> Result<Vec<Vec<u32>>> {
        let b = prompts.len();
        if b == 0 {
            return Ok(Vec::new());
        }
        let lens: Vec<usize> = prompts.iter().map(|p| p.len()).collect();
        let t0 = lens.iter().copied().max().context("no prompts")?;
        if t0 == 0 {
            bail!("empty prompt after tokenization");
        }
        let limit = self.seq_limit().saturating_sub(max_new.max(1));
        if t0 > limit {
            bail!("prompt of {t0} tokens exceeds the {limit}-token limit");
        }

        let mut ids = vec![pad_id; b * t0];
        for (i, p) in prompts.iter().enumerate() {
            ids[i * t0 + t0 - p.len()..(i + 1) * t0].copy_from_slice(p);
        }
        let ids = Tensor::from_vec(ids, (b, t0), &self.dev)?;

        let mut mask = prefill_mask(&lens, t0, None, &self.dev)?;

        let mut cache = None;
        let (logits, _) = self.forward(w, &ids, &mut cache, Some(&mask), false)?;
        let mut next = logits
            .argmax(D::Minus1)?
            .to_dtype(DType::U32)?
            .to_vec1::<u32>()?;

        let mut out: Vec<Vec<u32>> = vec![Vec::new(); b];
        let mut done = vec![false; b];
        for _ in 0..max_new {
            for i in 0..b {
                if done[i] {
                    continue;
                }
                let tok = next[i];
                if stop.contains(&tok) {
                    done[i] = true;
                    continue;
                }
                out[i].push(tok);
            }
            if done.iter().all(|d| *d) {
                break;
            }
            let input = Tensor::from_vec(next.clone(), (b, 1), &self.dev)?;
            // Appended tokens are all real, so only the original pad columns stay masked.
            // The cache grows by one key before attention runs, hence `+ 1`.
            let kv = cache.as_ref().map(|c| c.len).unwrap_or(0) + 1;
            let mut dec = vec![0f32; b * kv];
            for i in 0..b {
                let off = t0 - lens[i];
                for k in 0..off {
                    dec[i * kv + k] = f32::NEG_INFINITY;
                }
            }
            mask = Tensor::from_vec(dec, (b, 1, 1, kv), &self.dev)?;
            let (logits, _) = self.forward(w, &input, &mut cache, Some(&mask), false)?;
            next = logits
                .argmax(D::Minus1)?
                .to_dtype(DType::U32)?
                .to_vec1::<u32>()?;
        }
        Ok(out)
    }

    /// Log-probabilities of the next token for each prompt (KV cache disabled).
    pub fn next_token_logprobs(
        &self,
        w: &Weights,
        prompts: &[Vec<u32>],
        pad_id: u32,
    ) -> Result<Vec<Vec<f32>>> {
        let b = prompts.len();
        let lens: Vec<usize> = prompts.iter().map(|p| p.len()).collect();
        let t0 = lens.iter().copied().max().context("no prompts")?;
        let mut ids = vec![pad_id; b * t0];
        for (i, p) in prompts.iter().enumerate() {
            ids[i * t0 + t0 - p.len()..(i + 1) * t0].copy_from_slice(p);
        }
        let ids = Tensor::from_vec(ids, (b, t0), &self.dev)?;
        let mask = prefill_mask(&lens, t0, None, &self.dev)?;
        let mut cache = None;
        let (logits, _) = self.forward(w, &ids, &mut cache, Some(&mask), false)?;
        let logp = ops::log_softmax(&logits.to_dtype(DType::F32)?, D::Minus1)?;
        Ok(logp.to_vec2::<f32>()?)
    }
}

/// Load the hashed n-gram embedding table and projections for one PLE layer.
/// `mat` yields matrix weights (dense or quantized) and `tensor` yields the
/// table, norms and conv, so the dense and quantized loaders share this logic.
pub(crate) fn load_ple(
    c: &Config,
    w: &dyn Fn(&str) -> String,
    mat: &dyn Fn(&str) -> Result<W>,
    tensor: &dyn Fn(&str) -> Result<Tensor>,
    ple_index: usize,
) -> Result<Ple> {
    let n = c.ngram_size();
    let hpn = c.heads_per_ngram();
    let nheads = (n - 1) * hpn;
    let base = c.ngram_vocab_size_base.unwrap_or(20_000_000) as u64;
    let divisor = c.make_ngram_vocab_size_divisible_by.unwrap_or(128) as u64;
    let mut head_vocab = Vec::with_capacity(nheads);
    let mut head_offsets = Vec::with_capacity(nheads);
    let mut total = 0u64;
    // A GGUF states these directly; only derive them when absent.
    if let (Some(v), Some(o)) = (&c.ple_head_vocab_sizes, &c.ple_head_offsets) {
        total = o.last().copied().unwrap_or(0) + v.last().copied().unwrap_or(0);
        head_vocab = v.clone();
        head_offsets = o.clone();
    } else {
        for head in 0..nheads {
            // Each head gets its own prime vocab size, offset by its global index.
            let global = ple_index as u64 * nheads as u64 + head as u64;
            let size = nth_prime_after(base.saturating_sub(1), global + 1);
            head_vocab.push(size);
            head_offsets.push(total);
            total += size;
        }
    }
    let padded = total.div_ceil(divisor) * divisor;
    let ple_dim = c.ple_embed_dim.context("PLE layer without ple_embed_dim")?;
    let head_dim = ple_dim / nheads;
    // HF stores one row per head (head_dim wide); llama.cpp fuses all heads into
    // ple_embed_dim-wide rows in a single global table.
    let table = tensor(&w("ple.ple_embedding.ngram_embedding.weight"))?;
    let (rows, width) = table.dims2()?;
    if rows != padded as usize || (width != head_dim && width != ple_dim) {
        bail!(
            "PLE n-gram table is {rows}x{width}, expected {padded}x{head_dim} (HF) or \
             {padded}x{ple_dim} (GGUF)"
        );
    }
    Ok(Ple {
        embedding: table,
        key_proj: mat(&w("ple.key_proj.weight"))?,
        value_proj: mat(&w("ple.value_proj.weight"))?,
        norm_key: tensor(&w("ple.norm_key.weight"))?,
        norm_query: tensor(&w("ple.norm_query.weight"))?,
        norm_conv: tensor(&w("ple.norm_conv.weight"))?,
        conv: {
            let t = tensor(&w("ple.conv1d.weight"))?;
            let (ch, _, k) = t.dims3()?;
            t.reshape((ch, k))?.contiguous()?
        },
        multipliers: c.ple_layer_multipliers.clone().unwrap_or_else(|| {
            layer_multipliers(
                c.vocab_size.unwrap_or(0) as u64,
                n,
                ple_index as u64,
                c.seed.unwrap_or(1234),
            )
        }),
        head_vocab,
        head_offsets,
    })
}

fn load_ffn(vb: &VarBuilder, c: &Config, w: &dyn Fn(&str) -> String, inter: usize) -> Result<Ffn> {
    let h = c.hidden_size;
    // The feed-forward block is `mlp` in most checkpoints and `block_sparse_moe`
    // in Mixtral-style ones.
    let root = ["mlp", "block_sparse_moe", "feed_forward"]
        .into_iter()
        .find(|p| {
            vb.contains_tensor(&w(&format!("{p}.gate_proj.weight")))
                || vb.contains_tensor(&w(&format!("{p}.gate.weight")))
                || vb.contains_tensor(&w(&format!("{p}.experts.gate_up_proj")))
        })
        .unwrap_or("mlp");
    let f = |n: &str| w(&format!("{root}.{n}"));

    if !c.is_moe() {
        return Ok(Ffn {
            router: None,
            experts: Vec::new(),
            shared: None,
            shared_gate: None,
            gate: Some(W::Dense(linear(vb, &f("gate_proj.weight"), (inter, h))?)),
            up: Some(W::Dense(linear(vb, &f("up_proj.weight"), (inter, h))?)),
            down: Some(W::Dense(linear(vb, &f("down_proj.weight"), (h, inter))?)),
        });
    }

    // Always-on expert, whose projections may have their own width.
    let shared_root = ["shared_expert", "shared_experts"]
        .into_iter()
        .find(|s| vb.contains_tensor(&f(&format!("{s}.gate_proj.weight"))));
    let shared = match shared_root {
        Some(s) => Some(Expert {
            gate: W::Dense(any_linear(vb, &f(&format!("{s}.gate_proj.weight")))?),
            up: W::Dense(any_linear(vb, &f(&format!("{s}.up_proj.weight")))?),
            down: W::Dense(any_linear(vb, &f(&format!("{s}.down_proj.weight")))?),
        }),
        None => None,
    };
    // Sigmoid gate on the shared expert's output; some architectures omit it,
    // and its output width is 1, so it needs a shape-agnostic load.
    let shared_gate = ["shared_expert_gate", "shared_experts_gate"]
        .into_iter()
        .find(|g| vb.contains_tensor(&f(&format!("{g}.weight"))))
        .map(|g| any_linear(vb, &f(&format!("{g}.weight"))).map(W::Dense))
        .transpose()?;

    let router = W::Dense(linear(vb, &f("gate.weight"), (c.experts(), h))?);
    let moe_inter = c.moe_intermediate_size.unwrap_or(inter);
    let mut experts = Vec::with_capacity(c.experts());

    // Layout A: one fused 3-D tensor per projection (Qwen3-MoE).
    if vb.contains_tensor(&f("experts.gate_up_proj")) {
        let gu = vb.get((c.experts(), 2 * moe_inter, h), &f("experts.gate_up_proj"))?;
        let dn = vb.get((c.experts(), h, moe_inter), &f("experts.down_proj"))?;
        for e in 0..c.experts() {
            let e_gu = gu.narrow(0, e, 1)?.squeeze(0)?.contiguous()?;
            experts.push(Expert {
                gate: W::Dense(e_gu.narrow(0, 0, moe_inter)?.contiguous()?),
                up: W::Dense(e_gu.narrow(0, moe_inter, moe_inter)?.contiguous()?),
                down: W::Dense(dn.narrow(0, e, 1)?.squeeze(0)?.contiguous()?),
            });
        }
        return Ok(Ffn {
            router: Some(router),
            experts,
            shared,
            shared_gate,
            gate: None,
            up: None,
            down: None,
        });
    }

    // Layout B: one module per expert (Mixtral w1/w2/w3, Qwen2-MoE gate/up/down).
    let (mut gate, mut up, mut down) = (Vec::new(), Vec::new(), Vec::new());
    for e in 0..c.experts() {
        let p = |n: &str| f(&format!("experts.{e}.{n}"));
        if vb.contains_tensor(&p("w1.weight")) {
            gate.push(linear(vb, &p("w1.weight"), (moe_inter, h))?);
            down.push(linear(vb, &p("w2.weight"), (h, moe_inter))?);
            up.push(linear(vb, &p("w3.weight"), (moe_inter, h))?);
        } else {
            gate.push(linear(vb, &p("gate_proj.weight"), (moe_inter, h))?);
            up.push(linear(vb, &p("up_proj.weight"), (moe_inter, h))?);
            down.push(linear(vb, &p("down_proj.weight"), (h, moe_inter))?);
        }
    }
    for ((g, u), d) in gate.into_iter().zip(up).zip(down) {
        experts.push(Expert {
            gate: W::Dense(g),
            up: W::Dense(u),
            down: W::Dense(d),
        });
    }
    Ok(Ffn {
        router: Some(router),
        experts,
        shared,
        shared_gate,
        gate: None,
        up: None,
        down: None,
    })
}

#[cfg(test)]
mod tests {
    use super::rope_host;

    #[test]
    fn rope_host_partial_rotates_only_the_first_rd_dims() {
        let v: Vec<f32> = (1..=8).map(|i| i as f32).collect();
        let cos = vec![1.0f32, 0.5];
        let sin = vec![0.0f32, 0.0];
        let out = rope_host(&v, &cos, &sin, 4);
        // sin = 0: the rotary half is scaled, the tail (dims 4..8) is untouched.
        assert!((out[0] - 1.0).abs() < 1e-6);
        assert!((out[2] - 3.0).abs() < 1e-6);
        assert!((out[1] - 1.0).abs() < 1e-6);
        assert!((out[3] - 2.0).abs() < 1e-6);
        assert_eq!(&out[4..], &v[4..]);
    }
}
