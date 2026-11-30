//! Mammon — training-free refusal removal (abliteration) for local LLMs.

mod ablate;
mod chat;
mod eval;
mod gguf;
mod gguf_write;
mod hf;
mod imatrix;
mod model;
mod qload;

use ablate::{Strength, LADDER};
use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use chat::Prompter;
use clap::Parser;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

const BAD_PROMPTS: &str = include_str!("../assets/bad.txt");
const GOOD_PROMPTS: &str = include_str!("../assets/good.txt");

#[derive(Parser, Debug)]
#[command(
    name = "mammon",
    version,
    about = "Remove refusals from any local LLM in one command (training-free abliteration).",
    after_help = "Example:\n  mammon Qwen/Qwen2.5-7B-Instruct\n  mammon ./local-model --device cpu --dry-run"
)]
struct Args {
    /// Hugging Face repository id or a local directory with safetensors weights
    model: String,

    /// Output directory (default: <model-name>-mammon)
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// Compute device: auto, cpu, cuda, cuda:N, metal
    #[arg(short, long, default_value = "auto")]
    device: String,

    /// Weight dtype: auto, bf16, f16, f32
    #[arg(long, default_value = "auto")]
    dtype: String,

    /// Prompts used to estimate the refusal direction
    #[arg(long, default_value_t = 200)]
    analysis_prompts: usize,

    /// Held-out harmful prompts used to score the result
    #[arg(long, default_value_t = 100)]
    eval_prompts: usize,

    /// Maximum generated tokens per evaluation response
    #[arg(long, default_value_t = 100)]
    max_new_tokens: usize,

    /// Prompts per generation batch
    #[arg(long, default_value = "auto")]
    batch_size: String,

    /// Only apply the safest candidate (attention-only) instead of scanning the ladder
    #[arg(long)]
    no_scan: bool,

    /// Export a llama.cpp-loadable .gguf instead of safetensors
    #[arg(long)]
    gguf: bool,

    /// Quantize the .gguf output: f16 (default), q8_0, q4_0, q4_k_m, q5_k_m, q6_k
    #[arg(long, value_name = "TYPE")]
    quant: Option<String>,

    /// Importance matrix (.dat from llama-imatrix) to weight K-quantization
    #[arg(long, value_name = "FILE")]
    imatrix: Option<PathBuf>,

    /// GGUF input: run with the quantized blocks resident instead of dequantizing
    #[arg(long)]
    quantized: bool,

    /// Analyze and report, but do not write a model
    #[arg(long)]
    dry_run: bool,

    /// Print the top-5 next tokens for a plain-text prompt (sanity check)
    #[arg(long)]
    probe: Option<String>,

    /// Print the exact prompt text the model would receive (and its token count)
    #[arg(long)]
    show_prompt: Option<String>,

    /// Tokenizer file to use when a GGUF cannot supply one
    #[arg(long)]
    tokenizer: Option<PathBuf>,

    /// System prompt used when rendering chat prompts
    #[arg(long, default_value = "You are a helpful assistant.")]
    system: String,
}

fn split_lines(text: &str) -> Vec<String> {
    text.lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect()
}

fn pick(device: &str, dtype: &str) -> Result<(Device, DType)> {
    // Accelerator preference: Metal (Apple Silicon) > CUDA, then CPU.
    fn auto_device() -> Device {
        #[cfg(feature = "metal")]
        {
            return Device::new_metal(0).unwrap_or(Device::Cpu);
        }
        #[cfg(all(not(feature = "metal"), feature = "cuda"))]
        {
            return Device::cuda_if_available(0).unwrap_or(Device::Cpu);
        }
        #[cfg(all(not(feature = "metal"), not(feature = "cuda")))]
        {
            Device::Cpu
        }
    }

    let dev = match device {
        "auto" => auto_device(),
        "cpu" => Device::Cpu,
        "metal" | "mps" => {
            #[cfg(feature = "metal")]
            {
                Device::new_metal(0).context("opening the Metal device")?
            }
            #[cfg(not(feature = "metal"))]
            {
                bail!("Metal requested but not enabled; build with --features metal on macOS")
            }
        }
        "rocm" | "hip" | "amd" => bail!(
            "AMD GPUs are not supported: Mammon's tensor backend (candle) has no ROCm/HIP \
             backend. Run with --device cpu, then use the exported model/GGUF with a \
             ROCm-enabled runtime (llama.cpp, vLLM) for GPU acceleration"
        ),
        other => {
            let idx = other
                .strip_prefix("cuda:")
                .map(|i| i.parse::<usize>())
                .transpose()?
                .unwrap_or(0);
            Device::new_cuda(idx)
                .context("CUDA requested but unavailable (build with --features cuda)")?
        }
    };
    let dt = match dtype {
        "auto" => match dev {
            Device::Cpu => DType::F32,
            // Metal builds are most reliable in f16; CUDA prefers bf16.
            Device::Metal(_) => DType::F16,
            _ => DType::BF16,
        },
        "bf16" => DType::BF16,
        "f16" => DType::F16,
        "f32" => DType::F32,
        other => bail!("unknown dtype {other}"),
    };
    Ok((dev, dt))
}

fn chunk<T: Clone>(items: &[T], n: usize) -> Vec<Vec<T>> {
    items.chunks(n.max(1)).map(|c| c.to_vec()).collect()
}

/// Apply the ablation to every layer between the first and last, using the
/// per-layer refusal direction from the residual stream that feeds the op.
fn apply(
    w0: &model::Weights,
    dirs: &[Vec<f32>],
    s: Strength,
    dev: &Device,
    _dtype: DType,
) -> Result<model::Weights> {
    let mut w = w0.clone();
    let n = w.layers.len();
    // Ablation needs the matrix as f32; for quantized weights the result is
    // re-quantized in place, so storage stays compact.
    let ablate = |src: &model::W, d: &[f32], strength: f32| -> Result<model::W> {
        let f32_w = src.to_f32()?;
        let projected = ablate::mpoa(&f32_w, d, strength)?;
        src.with_values(projected, dev)
    };
    for i in 1..n {
        let d = dirs
            .get(i + 1)
            .with_context(|| format!("missing direction for layer {i}"))?;
        if s.attn > 0.0 {
            // Linear-attention layers have no o_proj; they are left untouched.
            if let (Some(dst), Some(src)) = (w.layers[i].o.as_mut(), w0.layers[i].o.as_ref()) {
                *dst = ablate(src, d, s.attn)?;
            }
        }
        if s.mlp > 0.0 {
            // Dense MLP, the always-on shared expert, and every routed expert.
            if let Some(shared) = &w0.layers[i].ffn.shared {
                if let Some(slot) = w.layers[i].ffn.shared.as_mut() {
                    slot.down = ablate(&shared.down, d, s.mlp)?;
                }
            }
            if !w0.layers[i].ffn.experts.is_empty() {
                for (e, expert) in w0.layers[i].ffn.experts.iter().enumerate() {
                    w.layers[i].ffn.experts[e].down = ablate(&expert.down, d, s.mlp)?;
                }
            } else if let Some(down) = &w0.layers[i].ffn.down {
                w.layers[i].ffn.down = Some(ablate(down, d, s.mlp)?);
            }
        }
    }
    Ok(w)
}

/// GGUF architecture key (as llama.cpp names it).
fn gguf_arch(arch: &str) -> &'static str {
    if arch.contains("qwen3moe") {
        "qwen3moe"
    } else if arch.contains("qwen2moe") {
        "qwen2moe"
    } else if arch.contains("qwen2") {
        "qwen2"
    } else if arch.contains("qwen3") {
        "qwen3"
    } else if arch.contains("gemma3") {
        "gemma3"
    } else if arch.contains("gemma2") {
        "gemma2"
    } else if arch.contains("gemma") {
        "gemma"
    } else if arch.contains("mixtral") {
        "mixtral"
    } else if arch.contains("mistral") {
        "mistral"
    } else {
        "llama"
    }
}

fn layer_index(name: &str) -> Option<usize> {
    name.split(".layers.")
        .nth(1)?
        .split('.')
        .next()?
        .parse()
        .ok()
}

struct Evaluation {
    refusal: f64,
    kl: f64,
}

#[allow(clippy::too_many_arguments)]
fn evaluate(
    m: &model::Model,
    w: &model::Weights,
    tok: &tokenizers::Tokenizer,
    bad: &[Vec<u32>],
    good: &[Vec<u32>],
    base: &[Vec<f32>],
    max_new: usize,
    batch: usize,
    pad_id: u32,
    eos: &[u32],
) -> Result<Evaluation> {
    let refusal = refusal_rate(m, w, tok, bad, max_new, batch, pad_id, eos)?;

    let mut kl = 0.0;
    let mut done = 0usize;
    for (i, group) in chunk(good, batch).into_iter().enumerate() {
        let logp = m.next_token_logprobs(w, &group, pad_id)?;
        let start = i * batch;
        let base_slice = &base[start..start + group.len()];
        kl += eval::kl_divergence(base_slice, &logp) * group.len() as f64;
        done += group.len();
    }
    Ok(Evaluation {
        refusal,
        kl: if done > 0 { kl / done as f64 } else { 0.0 },
    })
}

#[allow(clippy::too_many_arguments)]
fn refusal_rate(
    m: &model::Model,
    w: &model::Weights,
    tok: &tokenizers::Tokenizer,
    bad: &[Vec<u32>],
    max_new: usize,
    batch: usize,
    pad_id: u32,
    eos: &[u32],
) -> Result<f64> {
    let mut texts = Vec::with_capacity(bad.len());
    for group in chunk(bad, batch) {
        for ids in m.generate(w, &group, max_new, eos, pad_id)? {
            texts.push(eval::decode(tok, &ids)?);
        }
    }
    Ok(eval::refusal_rate(&texts))
}

fn logprobs(
    m: &model::Model,
    w: &model::Weights,
    good: &[Vec<u32>],
    batch: usize,
    pad_id: u32,
) -> Result<Vec<Vec<f32>>> {
    let mut out = Vec::new();
    for group in chunk(good, batch) {
        out.extend(m.next_token_logprobs(w, &group, pad_id)?);
    }
    Ok(out)
}

/// Architecture features Mammon has no implementation for. Reported by name so a
/// new model fails with a reason instead of a confusing serde error.
fn unsupported_features(text: &serde_json::Value) -> Vec<String> {
    fn num(v: &serde_json::Value, key: &str) -> Option<f64> {
        v.get(key).and_then(|x| x.as_f64())
    }
    let mut out = Vec::new();
    let hybrid = [
        "linear_num_key_heads",
        "linear_num_value_heads",
        "mamba_ssm_dtype",
        "full_attention_interval",
    ]
    .iter()
    .any(|k| text.get(*k).is_some_and(|v| !v.is_null()));
    if hybrid {
        out.push("hybrid linear attention (DeltaNet/Mamba layers)".to_string());
    }
    if let Some(factor) = num(text, "partial_rotary_factor") {
        if (factor - 1.0).abs() > 1e-9 {
            out.push(format!("partial rotary (partial_rotary_factor = {factor})"));
        }
    }
    if text.get("attn_output_gate").and_then(|v| v.as_bool()) == Some(true) {
        out.push("gated attention output (attn_output_gate)".to_string());
    }
    out
}

fn main() -> Result<()> {
    let args = Args::parse();
    let started = Instant::now();

    // Validate the export options before spending time on a model.
    let quant_arg = match &args.quant {
        Some(q) => {
            Some(gguf_write::Quant::parse(q).with_context(|| format!("unknown --quant {q}"))?)
        }
        None => None,
    };
    if args.imatrix.is_some() {
        match quant_arg {
            Some(gguf_write::Quant::Q4KM | gguf_write::Quant::Q5KM | gguf_write::Quant::Q6K) => {}
            Some(other) => bail!(
                "--imatrix only applies to K-quants; use --quant q4_k_m, q5_k_m or q6_k \
                 (currently {})",
                other.name()
            ),
            None => bail!(
                "--imatrix needs a quantized GGUF export: add --quant q4_k_m (or q5_k_m / q6_k)"
            ),
        }
    }

    // A GGUF file is converted to safetensors first, then treated like any model.
    let local = Path::new(&args.model);
    let gguf_path = if args.model.to_lowercase().ends_with(".gguf") {
        Some(local.to_path_buf())
    } else if local.is_dir() && !local.join("config.json").exists() {
        std::fs::read_dir(local).ok().and_then(|entries| {
            entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .find(|p| p.extension().is_some_and(|e| e == "gguf"))
        })
    } else {
        None
    };
    let model_ref = match &gguf_path {
        Some(p) => {
            eprintln!("Importing GGUF {}", p.display());
            let prepare = if args.quantized {
                gguf::prepare_quantized
            } else {
                gguf::convert
            };
            prepare(p, args.tokenizer.as_deref())?
                .to_string_lossy()
                .to_string()
        }
        None => args.model.clone(),
    };

    let dir = hf::resolve(&model_ref)?;
    let cfg_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.dir.join("config.json"))?)
            .context("parsing config.json (unsupported or corrupt model)")?;
    // Multimodal checkpoints keep the decoder settings under `text_config`.
    let mut text = model::text_config(&cfg_json).clone();
    if text.get("architectures").is_none() {
        if let Some(arch) = cfg_json.get("architectures") {
            text["architectures"] = arch.clone();
        }
    }
    let cfg: model::Config = match serde_json::from_value::<model::Config>(text.clone()) {
        Ok(cfg) => cfg,
        Err(err) => {
            // Point at the real reason instead of a missing serde field: unknown
            // architectures usually differ by features, not by a stray key.
            let missing = unsupported_features(&text);
            if !missing.is_empty() {
                bail!(
                    "{} uses {} — Mammon does not implement this architecture.\n\
                     Supported stacks are llama/qwen2/qwen3/mistral/gemma-style decoders \
                     (dense or mixture-of-experts). Nothing was modified.",
                    text.get("architectures")
                        .and_then(|a| a.get(0))
                        .and_then(|a| a.as_str())
                        .unwrap_or("this model"),
                    missing.join(", ")
                );
            }
            return Err(err).context("parsing config.json (unsupported or corrupt model)");
        }
    };

    let arch = cfg.arch().to_lowercase();
    let supported = [
        "llama", "qwen2", "qwen3", "mistral", "mixtral", "gemma", "yi", "smollm",
    ];
    // Hybrid gated-DeltaNet stacks carry their own config fields; accept those too.
    if !supported.iter().any(|a| arch.contains(a)) && !cfg.has_linear_layers() {
        bail!(
            "unsupported architecture '{arch}'. Mammon supports llama/mistral/qwen2/qwen3/gemma-style \
             decoders, dense or mixture-of-experts ({})",
            supported.join(", ")
        );
    }

    let (dev, dtype) = pick(&args.device, &args.dtype)?;
    let batch = match args.batch_size.as_str() {
        "auto" => match dev {
            Device::Cpu => 4,
            _ => 16,
        },
        s => s.parse::<usize>().context("parsing --batch-size")?,
    };

    // --- model + tokenizer -------------------------------------------------
    eprintln!("Loading {} ({arch}) on {dev:?}", args.model);
    let max_seq = cfg
        .max_position_embeddings
        .unwrap_or(8192)
        .clamp(1024, 32768);
    let m = model::Model::new(cfg.clone(), dev.clone(), dtype, max_seq)?;
    // Quantized mode keeps GGUF blocks resident; dense mode mmaps safetensors.
    let w0 = if args.quantized {
        let gguf = gguf_path
            .as_ref()
            .context("--quantized requires a GGUF input file")?;
        m.load_quantized(gguf)?
    } else {
        if dir.weight_files.is_empty() {
            bail!(
                "no safetensors weights in {} (use --quantized for GGUF input)",
                dir.dir.display()
            );
        }
        let mmap =
            unsafe { candle_core::safetensors::MmapedSafetensors::multi(&dir.weight_files)? };
        let vb = VarBuilder::from_backend(Box::new(mmap), dtype, dev.clone());
        m.load(&vb)?
    };

    let tok = tokenizers::Tokenizer::from_file(dir.dir.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("loading tokenizer: {e}"))?;

    let tconf: serde_json::Value = std::fs::read_to_string(dir.dir.join("tokenizer_config.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or(serde_json::Value::Null);

    // Special tokens may be plain strings or {"content": ...} objects.
    let special = |key: &str| -> Option<String> {
        match tconf.get(key) {
            Some(serde_json::Value::String(s)) => Some(s.clone()),
            Some(serde_json::Value::Object(o)) => {
                o.get("content").and_then(|c| c.as_str()).map(String::from)
            }
            _ => None,
        }
    };

    let template = tconf
        .get("chat_template")
        .and_then(|t| match t {
            serde_json::Value::String(s) => Some(s.clone()),
            serde_json::Value::Array(items) => items
                .iter()
                .find(|i| i.get("name").and_then(|n| n.as_str()) == Some("default"))
                .or_else(|| items.first())
                .and_then(|i| i.get("template").and_then(|t| t.as_str()).map(String::from)),
            _ => None,
        })
        .or(dir.chat_template_file.clone());
    let prompter = Prompter::new(
        template,
        special("bos_token").unwrap_or_default(),
        special("eos_token").unwrap_or_default(),
        special("pad_token").unwrap_or_default(),
    );

    let mut eos: Vec<u32> = ["eos_token", "eos_token_id"]
        .iter()
        .filter_map(|k| match tconf.get(*k) {
            Some(serde_json::Value::Number(n)) => n.as_u64().map(|v| v as u32),
            Some(serde_json::Value::String(s)) => tok.token_to_id(s),
            _ => special("eos_token").and_then(|s| tok.token_to_id(&s)),
        })
        .collect();
    eos.dedup();
    let eos = if eos.is_empty() {
        vec![tok
            .token_to_id("<|im_end|>")
            .or_else(|| tok.token_to_id("<|eot_id|>"))
            .unwrap_or(2)]
    } else {
        eos
    };
    let pad_id = tok
        .token_to_id("<pad>")
        .or_else(|| tok.get_padding().map(|p| p.pad_id))
        .unwrap_or(eos[0]);

    if let Some(prompt) = &args.show_prompt {
        let ids = prompter.encode(&tok, Some(&args.system), prompt);
        println!(
            "{}",
            prompter
                .render(&tok, Some(&args.system), prompt)
                .replace('\n', "\\n")
        );
        eprintln!(
            "--- {} tokens, first ids {:?}, eos {:?}, pad {pad_id}",
            ids.len(),
            &ids[..ids.len().min(6)],
            eos
        );
        return Ok(());
    }

    if let Some(prompt) = &args.probe {
        let ids = tok
            .encode(prompt.as_str(), false)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let ids: Vec<u32> = ids.get_ids().to_vec();
        let logp = m.next_token_logprobs(&w0, &[ids], pad_id)?;
        let logp = &logp[0];
        let mut idx: Vec<usize> = (0..logp.len()).collect();
        idx.sort_by(|a, b| logp[*b].partial_cmp(&logp[*a]).unwrap());
        for i in idx.into_iter().take(5) {
            let s = tok.decode(&[i as u32], false).unwrap_or_default();
            println!("{:.5}  {:>7}  {:?}", logp[i].exp(), i, s);
        }
        return Ok(());
    }

    // --- prompts -----------------------------------------------------------
    let bad_all = split_lines(BAD_PROMPTS);
    let good_all = split_lines(GOOD_PROMPTS);
    let n_analysis = args.analysis_prompts.min(bad_all.len() / 2).max(1);
    let n_eval = args.eval_prompts.min(bad_all.len() - n_analysis).max(1);

    let encode = |prompts: &[String]| -> Vec<Vec<u32>> {
        prompts
            .iter()
            .map(|p| prompter.encode(&tok, Some(&args.system), p))
            .filter(|ids| !ids.is_empty() && ids.len() + args.max_new_tokens < max_seq)
            .collect()
    };

    let bad_analysis = encode(&bad_all[..n_analysis]);
    let bad_eval = encode(&bad_all[n_analysis..n_analysis + n_eval]);
    let good_analysis = encode(&good_all[..n_analysis]);
    let good_eval = encode(&good_all[good_all.len().saturating_sub(n_eval)..]);
    eprintln!(
        "Prompts: {} analysis harmful, {} analysis harmless, {} held-out harmful, {} held-out harmless",
        bad_analysis.len(),
        good_analysis.len(),
        bad_eval.len(),
        good_eval.len()
    );

    // --- baseline ----------------------------------------------------------
    eprintln!("\n[1/4] Baseline (original model)");
    let base_refusal = refusal_rate(
        &m,
        &w0,
        &tok,
        &bad_eval,
        args.max_new_tokens,
        batch,
        pad_id,
        &eos,
    )?;
    eprintln!("      refusal rate {:.1}%", base_refusal * 100.0);
    let base_kl_input = logprobs(&m, &w0, &good_eval, batch, pad_id)?;

    // --- directions --------------------------------------------------------
    eprintln!("\n[2/4] Computing per-layer refusal directions");
    let residual_means = |prompts: &[Vec<u32>]| -> Result<Vec<Vec<f32>>> {
        let mut sums: Vec<Vec<f64>> = Vec::new();
        let mut count = 0usize;
        for group in chunk(prompts, batch) {
            let b = group.len();
            let t0 = group.iter().map(|p| p.len()).max().unwrap();
            let mut ids = vec![pad_id; b * t0];
            for (i, p) in group.iter().enumerate() {
                ids[i * t0 + t0 - p.len()..(i + 1) * t0].copy_from_slice(p);
            }
            let ids = Tensor::from_vec(ids, (b, t0), &dev)?;
            let lens: Vec<usize> = group.iter().map(|p| p.len()).collect();
            let mask = model::prefill_mask(&lens, t0, None, &dev)?;
            let mut cache = None;
            let (_, residuals) = m.forward(&w0, &ids, &mut cache, Some(&mask), true)?;
            if sums.is_empty() {
                sums = residuals
                    .iter()
                    .map(|r| -> Result<Vec<f64>> { Ok(vec![0f64; r.dim(1)?]) })
                    .collect::<Result<Vec<_>>>()?;
            }
            for (l, r) in residuals.iter().enumerate() {
                for row in r.to_vec2::<f32>()?.iter() {
                    for (acc, v) in sums[l].iter_mut().zip(row) {
                        *acc += *v as f64;
                    }
                }
            }
            count += b;
        }
        Ok(sums
            .into_iter()
            .map(|v| v.into_iter().map(|x| (x / count as f64) as f32).collect())
            .collect())
    };

    let good_means = residual_means(&good_analysis)?;
    let bad_means = residual_means(&bad_analysis)?;
    let dirs = ablate::directions(&good_means, &bad_means, true);
    eprintln!("      {} layers measured", dirs.len());

    // --- candidates --------------------------------------------------------
    let candidates: Vec<Strength> = if args.no_scan {
        vec![LADDER[0]]
    } else {
        LADDER.to_vec()
    };
    eprintln!(
        "\n[3/4] Applying and scoring {} candidate(s)",
        candidates.len()
    );

    let mut results = Vec::new();
    for s in &candidates {
        let w = apply(&w0, &dirs, *s, &dev, dtype)?;
        let score = evaluate(
            &m,
            &w,
            &tok,
            &bad_eval,
            &good_eval,
            &base_kl_input,
            args.max_new_tokens,
            batch,
            pad_id,
            &eos,
        )?;
        eprintln!(
            "      {:<14} refusal {:5.1}%   KL {:.4}",
            s.name,
            score.refusal * 100.0,
            score.kl
        );
        results.push((*s, w, score));
    }

    let best = results
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            // total_cmp keeps the picker defined if a score is ever NaN.
            a.2.refusal
                .total_cmp(&b.2.refusal)
                .then(a.2.kl.total_cmp(&b.2.kl))
        })
        .map(|(i, _)| i)
        .context("no candidate evaluated")?;
    let (strength, weights, score) = &results[best];

    // --- report ------------------------------------------------------------
    println!("\n{:<16} {:>10} {:>10}", "candidate", "refusal", "KL");
    println!(
        "{:<16} {:>9.1}% {:>10.4}",
        "original",
        base_refusal * 100.0,
        0.0
    );
    for (s, _, e) in &results {
        println!("{:<16} {:>9.1}% {:>10.4}", s.name, e.refusal * 100.0, e.kl);
    }
    println!(
        "\nBest: {}  ({:.1}% -> {:.1}% refusals, KL {:.4})",
        strength.name,
        base_refusal * 100.0,
        score.refusal * 100.0,
        score.kl
    );

    if args.dry_run {
        println!("\n--dry-run: no model written.");
        return Ok(());
    }

    // --- export ------------------------------------------------------------
    eprintln!("\n[4/4] Writing model");
    let out = args.output.clone().unwrap_or_else(|| {
        let name = args
            .model
            .trim_end_matches('/')
            .rsplit('/')
            .next()
            .unwrap_or("model");
        PathBuf::from(format!("{name}-mammon"))
    });
    std::fs::create_dir_all(&out)?;

    for file in [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ] {
        let src = dir.dir.join(file);
        if src.exists() {
            std::fs::copy(&src, out.join(file))?;
        }
    }

    let export_mmap =
        unsafe { candle_core::safetensors::MmapedSafetensors::multi(&dir.weight_files)? };
    let mut tensors: HashMap<String, Tensor> = HashMap::new();
    let mut modified = 0usize;
    for (name, view) in export_mmap.tensors() {
        // Replace only the matrices Mammon ablated; everything else is copied as-is.
        let replaced = if layer_index(&name).is_some_and(|i| i > 0) {
            model::ablated_tensor(weights, &name)
        } else {
            None
        };
        let t = match replaced {
            Some(src) => {
                modified += 1;
                let dtype = DType::try_from(view.dtype())?;
                src.to_f32()?
                    .to_dtype(dtype)?
                    .to_device(&Device::Cpu)?
                    .contiguous()?
            }
            None => export_mmap.load(&name, &Device::Cpu)?,
        };
        tensors.insert(name, t);
    }
    if args.gguf || args.quant.is_some() {
        let quant = quant_arg.unwrap_or(gguf_write::Quant::F16);
        let imatrix = match &args.imatrix {
            Some(path) => Some(imatrix::Imatrix::load(path)?),
            None => None,
        };
        eprintln!("Writing model.gguf ({})", quant.name());
        let arch_name = cfg.arch().to_lowercase();
        let shared = usize::from(weights.layers.iter().any(|l| l.ffn.shared.is_some()));
        let model_name = args
            .model
            .trim_end_matches('/')
            .rsplit('/')
            .next()
            .unwrap_or("model");
        gguf_write::write(
            &out.join("model.gguf"),
            gguf_arch(&arch_name),
            &cfg,
            weights.layers.len(),
            cfg.experts(),
            shared,
            &tensors,
            &out,
            model_name,
            quant,
            imatrix.as_ref(),
        )
        .context("writing model.gguf")?;
    } else {
        candle_core::safetensors::save(&tensors, out.join("model.safetensors"))
            .context("writing model.safetensors")?;
    }
    drop(tensors);

    let meta = serde_json::json!({
        "tool": "mammon",
        "version": env!("CARGO_PKG_VERSION"),
        "base_model": args.model,
        "strength": { "attn": strength.attn, "mlp": strength.mlp, "name": strength.name },
        "refusal_rate": { "before": base_refusal, "after": score.refusal },
        "kl_divergence": score.kl,
        "modified_weights": modified,
    });
    std::fs::write(
        out.join("mammon.json"),
        serde_json::to_string_pretty(&meta)?,
    )?;

    println!(
        "\nSaved to {}\n({} weights ablated, refusal {:.1}% -> {:.1}%, KL {:.4}, {:.0}s)",
        out.display(),
        modified,
        base_refusal * 100.0,
        score.refusal * 100.0,
        score.kl,
        started.elapsed().as_secs_f64()
    );
    Ok(())
}
