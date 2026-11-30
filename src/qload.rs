//! Quantized inference: build model weights straight from a GGUF file, keeping
//! tensors in their block format (`QMatMul`) instead of dequantizing to bf16.
//!
//! A 4-bit 35B model stays ~21 GiB in memory rather than ~70 GiB, which is what
//! makes 24 GiB GPUs viable. Dequantization happens inside each matmul, and
//! ablation dequantizes only the individual matrices it rewrites before
//! re-quantizing them on the target device.

use crate::gguf::{hf_name, verify_qwen4, Shards};
use anyhow::{bail, Context, Result};
use candle_core::quantized::{GgmlDType, QStorage, QTensor};
use candle_core::{DType, Device, Tensor};
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use crate::model::{Config, Expert, Ffn, Hc, Indexer, Layer, LinearAttn, Model, Ple, Weights, W};

/// Tensors read out of a GGUF and keyed by their Hugging Face names.
pub struct Quantized {
    /// 2-D matrices (experts already split) in block format.
    matrices: HashMap<String, Arc<QTensor>>,
    /// 1-D tensors (norms, biases, expert gates) as f32.
    vectors: HashMap<String, Tensor>,
    /// Token embedding, dequantized because it is a lookup table.
    embed: Tensor,
}

fn split_experts(
    qt: &QTensor,
    layer: usize,
    proj: &str,
    dtype: GgmlDType,
    dev: &Device,
    out: &mut HashMap<String, Arc<QTensor>>,
) -> Result<()> {
    let dims = qt.shape().dims().to_vec();
    if dims.len() != 3 {
        bail!("expert tensor is not 3-D: {dims:?}");
    }
    let (experts, rows, cols) = (dims[0], dims[1], dims[2]);
    let bytes = qt.data()?;
    let per = bytes.len() / experts;
    // Blocks run along the last dim, so every expert plane is block-aligned.
    if bytes.len() % experts != 0 {
        bail!("expert tensor byte length is not divisible by {experts}");
    }
    for e in 0..experts {
        let slice = bytes[e * per..(e + 1) * per].to_vec();
        let storage = QStorage::from_data(Cow::Owned(slice), dev, dtype)?;
        let single = QTensor::new(storage, (rows, cols))?;
        out.insert(
            format!("model.layers.{layer}.mlp.experts.{e}.{proj}.weight"),
            Arc::new(single),
        );
    }
    Ok(())
}

impl Quantized {
    pub fn load(path: &Path, dev: &Device) -> Result<Self> {
        // Opens every shard of a split checkpoint, each with its own header.
        let mut shards = Shards::open(path)?;
        let cpu = Device::Cpu;
        let mut matrices: HashMap<String, Arc<QTensor>> = HashMap::new();
        let mut vectors: HashMap<String, Tensor> = HashMap::new();
        let mut embed = None;

        for (name, shard) in shards.names() {
            let rank = shards.shape(&name).map(|s| s.rank()).unwrap_or(0);
            // Depthwise convs are 3-D but applied by hand, so keep them dense.
            if name.ends_with("conv1d.weight") {
                let t = shards
                    .read(&name, shard, &cpu)?
                    .dequantize(&cpu)?
                    .to_dtype(DType::F32)?;
                let t = match t.rank() {
                    3 => {
                        let (ch, _, k) = t.dims3()?;
                        t.reshape((ch, k))?.contiguous()?
                    }
                    _ => t,
                };
                if let Some(hf) = hf_name(&name) {
                    vectors.insert(hf, t.to_device(dev)?);
                }
                continue;
            }
            if rank >= 3 {
                // Fused expert stacks: split into per-expert matrices.
                let qt = shards.read(&name, shard, &cpu)?;
                let layer = name
                    .strip_prefix("blk.")
                    .and_then(|r| r.split('.').next())
                    .and_then(|i| i.parse::<usize>().ok());
                let proj = if name.contains("gate_exps") {
                    "gate_proj"
                } else if name.contains("up_exps") {
                    "up_proj"
                } else if name.contains("down_exps") {
                    "down_proj"
                } else {
                    bail!("unexpected 3-D tensor {name}");
                };
                match layer {
                    Some(l) => {
                        let dtype = qt.dtype();
                        split_experts(&qt, l, proj, dtype, dev, &mut matrices)?;
                    }
                    None => bail!("unexpected 3-D tensor {name}"),
                }
                continue;
            }
            // Matrices are read straight onto the compute device; 1-D tensors are
            // dequantized on the host and then moved.
            let read_dev = if rank >= 2 { dev } else { &cpu };
            let qt = shards.read(&name, shard, read_dev)?;
            if name == "token_embd.weight" {
                embed = Some(qt.dequantize(dev)?);
                continue;
            }
            match hf_name(&name) {
                Some(hf) => {
                    if rank == 1 {
                        vectors.insert(
                            hf,
                            qt.dequantize(&cpu)?.to_dtype(DType::F32)?.to_device(dev)?,
                        );
                    } else {
                        matrices.insert(hf, Arc::new(qt));
                    }
                }
                None => eprintln!("  skipping unhandled tensor {name}"),
            }
        }
        Ok(Self {
            matrices,
            vectors,
            embed: embed.context("GGUF has no token_embd.weight")?,
        })
    }

    fn mat(&self, name: &str) -> Result<W> {
        let qt = self
            .matrices
            .get(name)
            .with_context(|| format!("missing quantized tensor {name}"))?;
        W::from_arc(qt.clone())
    }

    fn mat_opt(&self, name: &str) -> Result<Option<W>> {
        match self.matrices.get(name) {
            Some(qt) => Ok(Some(W::from_arc(qt.clone())?)),
            None => Ok(None),
        }
    }

    fn vec(&self, name: &str) -> Result<Tensor> {
        self.vectors
            .get(name)
            .cloned()
            .with_context(|| format!("missing tensor {name}"))
    }

    fn vec_opt(&self, name: &str) -> Option<Tensor> {
        self.vectors.get(name).cloned()
    }

    /// Whether a Hugging Face tensor name was mapped from the source GGUF.
    fn has(&self, hf: &str) -> bool {
        self.matrices.contains_key(hf) || self.vectors.contains_key(hf)
    }

    /// Hyper-connection mixer for one layer or for the final mix-down.
    fn hc(&self, name: &str) -> Result<Hc> {
        Ok(Hc {
            norm: self.vec(&format!("{name}.hc_norm.weight"))?,
            mix_down: self.mat(&format!("{name}.input_mix_weight_down.weight"))?,
            mix_up: self.mat(&format!("{name}.input_mix_weight_up.weight"))?,
            inject: self.mat_opt(&format!("{name}.block_inject_weight.weight"))?,
        })
    }

    /// GGUF stores the QSA indexer as separate q/k projections; the model wants
    /// one fused (q rows, then k rows) matrix. Fuse them, or accept a fused one.
    fn indexer_qk(&self, prefix: &str, dev: &Device) -> Result<W> {
        if let Some(w) = self.mat_opt(&format!("{prefix}.index_qk_proj.weight"))? {
            return Ok(w);
        }
        let half = |n: &str| -> Result<Tensor> {
            let full = format!("{prefix}.{n}.weight");
            let qt = self
                .matrices
                .get(&full)
                .with_context(|| format!("missing quantized tensor {full}"))?;
            Ok(qt.dequantize(dev)?.to_dtype(DType::F32)?)
        };
        Ok(W::Dense(Tensor::cat(
            &[half("q_proj")?, half("k_proj")?],
            0,
        )?))
    }

    /// PLE block for one layer, using the quantized tables.
    fn ple(&self, c: &Config, w: &dyn Fn(&str) -> String, pos: usize) -> Result<Ple> {
        crate::model::load_ple(c, w, &|n| self.mat(n), &|n| self.vec(n), pos)
    }
}

impl Model {
    /// Load weights keeping quantized matrices in block form.
    pub fn load_quantized(&self, src: &Path) -> Result<Weights> {
        let q = Quantized::load(src, &self.dev)?;
        let c = &self.cfg;
        // Fail closed: a Qwen4-Exp block whose weights did not map must not load
        // empty, and a block present in the file but absent from config.json
        // would otherwise be silently skipped.
        verify_qwen4(c, &|n: &str| q.has(n))?;
        let present = |needle: &str| {
            q.matrices
                .keys()
                .chain(q.vectors.keys())
                .any(|k| k.contains(needle))
        };
        if (present("hyper_connection") && !c.is_hyper())
            || (present(".ple.") && c.ple_layer_ids.is_none())
            || (present(".indexer.") && c.indexer_n_heads.is_none())
        {
            bail!(
                "this GGUF carries Qwen4-Exp blocks (hyper-connections/PLE/QSA) that \
                 config.json does not declare, so they would load empty"
            );
        }
        // Ple.embedding is a dense lookup table; the real fused PLE table is far too
        // large to dequantize, and no quantized row lookup exists yet.
        if c.ple_layer_ids.as_ref().is_some_and(|ids| !ids.is_empty()) {
            bail!(
                "--quantized does not support PLE: the fused n-gram table \
                 (per_layer_token_embd) cannot be dequantized; run without --quantized \
                 if the table fits in RAM"
            );
        }
        let prefix = if q
            .matrices
            .contains_key("model.layers.0.self_attn.q_proj.weight")
            || q.vectors
                .contains_key("model.layers.0.input_layernorm.weight")
        {
            "model"
        } else {
            "model.language_model"
        };
        let mut layers = Vec::with_capacity(c.num_hidden_layers);
        for i in 0..c.num_hidden_layers {
            let p = format!("{prefix}.layers.{i}");
            let f = |n: &str| format!("{p}.{n}");
            let root = ["mlp", "block_sparse_moe"]
                .into_iter()
                .find(|r| q.matrices.contains_key(&f(&format!("{r}.gate.weight"))))
                .unwrap_or("mlp");
            let m = |n: &str| format!("{p}.{root}.{n}");

            let experts = if c.is_moe() {
                (0..c.experts())
                    .map(|e| -> Result<Expert> {
                        Ok(Expert {
                            gate: q.mat(&f(&format!("{root}.experts.{e}.gate_proj.weight")))?,
                            up: q.mat(&f(&format!("{root}.experts.{e}.up_proj.weight")))?,
                            down: q.mat(&f(&format!("{root}.experts.{e}.down_proj.weight")))?,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?
            } else {
                Vec::new()
            };
            let shared = if q
                .matrices
                .contains_key(&m("shared_expert.gate_proj.weight"))
            {
                Some(Expert {
                    gate: q.mat(&m("shared_expert.gate_proj.weight"))?,
                    up: q.mat(&m("shared_expert.up_proj.weight"))?,
                    down: q.mat(&m("shared_expert.down_proj.weight"))?,
                })
            } else {
                None
            };
            let ffn = Ffn {
                router: q.mat_opt(&m("gate.weight"))?,
                experts,
                shared,
                shared_gate: q.mat_opt(&m("shared_expert_gate.weight"))?,
                gate: q.mat_opt(&m("gate_proj.weight"))?,
                up: q.mat_opt(&m("up_proj.weight"))?,
                down: q.mat_opt(&m("down_proj.weight"))?,
            };
            let conv_name = f("linear_attn.conv1d.weight");
            let is_lin = c.is_linear_layer(i);
            let lin = if is_lin {
                Some(LinearAttn {
                    qkv: q.mat(&f("linear_attn.in_proj_qkv.weight"))?,
                    z: q.mat(&f("linear_attn.in_proj_z.weight"))?,
                    a: q.mat(&f("linear_attn.in_proj_a.weight"))?,
                    b: q.mat(&f("linear_attn.in_proj_b.weight"))?,
                    conv: {
                        let t = q.vec(&conv_name)?;
                        match t.rank() {
                            3 => {
                                let (ch, _, k) = t.dims3()?;
                                t.reshape((ch, k))?.contiguous()?
                            }
                            _ => t,
                        }
                    },
                    a_log: q.vec(&f("linear_attn.A_log"))?,
                    dt_bias: q.vec(&f("linear_attn.dt_bias"))?,
                    norm: q.vec(&f("linear_attn.norm.weight"))?,
                    out: q.mat(&f("linear_attn.out_proj.weight"))?,
                })
            } else {
                None
            };
            let (qq, kk, vv, oo) = if is_lin {
                (None, None, None, None)
            } else {
                (
                    Some(q.mat(&f("self_attn.q_proj.weight"))?),
                    Some(q.mat(&f("self_attn.k_proj.weight"))?),
                    Some(q.mat(&f("self_attn.v_proj.weight"))?),
                    Some(q.mat(&f("self_attn.o_proj.weight"))?),
                )
            };
            layers.push(Layer {
                ln1: q.vec_opt(&f("input_layernorm.weight")),
                ln2: q.vec_opt(&f("post_attention_layernorm.weight")),
                ln3: q.vec_opt(&f("pre_feedforward_layernorm.weight")),
                ln4: q.vec_opt(&f("post_feedforward_layernorm.weight")),
                q: qq,
                k: kk,
                v: vv,
                o: oo,
                lin,
                qb: q.vec_opt(&f("self_attn.q_proj.bias")),
                kb: q.vec_opt(&f("self_attn.k_proj.bias")),
                vb: q.vec_opt(&f("self_attn.v_proj.bias")),
                q_norm: q.vec_opt(&f("self_attn.q_norm.weight")),
                k_norm: q.vec_opt(&f("self_attn.k_norm.weight")),
                ffn,
                hc_attn: if c.is_hyper() {
                    Some(q.hc(&f("attn_hyper_connection"))?)
                } else {
                    None
                },
                hc_mlp: if c.is_hyper() {
                    Some(q.hc(&f("mlp_hyper_connection"))?)
                } else {
                    None
                },
                indexer: if c.indexer_n_heads.is_some() && !is_lin {
                    Some(Indexer {
                        qk_proj: q.indexer_qk(&f("self_attn.indexer"), &self.dev)?,
                        q_norm: q.vec(&f("self_attn.indexer.q_layernorm.weight"))?,
                        k_norm: q.vec(&f("self_attn.indexer.k_layernorm.weight"))?,
                    })
                } else {
                    None
                },
                ple: c
                    .ple_layer_ids
                    .as_ref()
                    .and_then(|ids| ids.iter().position(|idx| *idx == i + 1))
                    .map(|pos| q.ple(c, &f, pos))
                    .transpose()?,
                layer_scalar: q.vec_opt(&f("layer_scalar")),
            });
        }
        let lm_head = q.mat_opt(&format!("{prefix}.lm_head.weight"))?;
        let lm_head = match lm_head {
            Some(w) => Some(w),
            None => q.mat_opt("lm_head.weight")?,
        };
        Ok(Weights {
            embed: q.embed.clone(),
            layers,
            norm: q.vec_opt(&format!("{prefix}.norm.weight")),
            hc_out: if c.is_hyper() {
                Some(q.hc(&format!("{prefix}.hyper_connection_mixer"))?)
            } else {
                None
            },
            lm_head,
        })
    }
}
