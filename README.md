<div align="center">

# MAMMON

**Training-free refusal removal for local LLMs — one command, pure Rust.**

![Rust](https://img.shields.io/badge/rust-1.75%2B-orange?logo=rust)
![License](https://img.shields.io/badge/license-Apache--2.0-blue)
![Backends](https://img.shields.io/badge/backends-CPU%20%7C%20CUDA%20%7C%20Metal-informational)
![Formats](https://img.shields.io/badge/io-safetensors%20%7C%20GGUF-informational)
![Tests](https://img.shields.io/badge/tests-10%2F10-brightgreen)

```sh
mammon Qwen/Qwen2.5-7B-Instruct
```

Downloads the model, finds the refusal direction in its own activations, removes it
from the weights without damaging their row magnitudes, scores three strengths on
held-out prompts, keeps the winner, and writes a ready-to-load model.

No Python. No PyTorch. No training. No `llama.cpp`.

</div>

---

> [!WARNING]
> **For research use only.**
>
> Mammon deliberately removes safety behaviour from language models. It is
> published for security research, red-teaming and the study of model alignment.
>
> **You are solely responsible for how you use it and for any model you produce
> with it.** The author accepts no responsibility or liability for any harm,
> unlawful use, misuse or damage of any kind arising from the use of this
> software or of models created with it. Do not deploy ablated models to the
> public or to end users. Comply with the licence of every model you modify and
> with the laws of your jurisdiction; abliteration of some models or for some
> purposes may be illegal where you live.

---

## Why this exists

Every open abliteration tool is a pile of Python, `transformers`, and CUDA SDKs.
Mammon is a single static binary that does the whole job — measure, ablate, score,
export — and can read and write GGUF directly, including K-quants and importance
matrices, without shelling out to anything.

| | |
|---|---|
| **One binary** | `cargo build --release` — no Python env, no `torch`, no CUDA SDK for the CPU build |
| **Effective** | lowest refusal rate in our benchmark, with 2× less distribution damage than the closest classic implementation |
| **Honest** | scores every candidate it applies and reports the numbers it measured, not the ones it hoped for |
| **Fast** | 41× faster on a GPU than on 22 CPU cores for the same run |
| **Portable output** | safetensors, or GGUF (F16 → Q4_K/Q5_K/Q6_K, with optional imatrix) |
| **Big models** | `--quantized` keeps 4-bit blocks resident: a 30B MoE runs in 18 GiB of VRAM |

## Quick start

```sh
cargo build --release

# abliterate and export (auto: GPU if built with a backend, else CPU)
./target/release/mammon Qwen/Qwen2.5-7B-Instruct

# look before you leap
./target/release/mammon ./models/llama-3.2-3b --dry-run

# GGUF in, quantized GGUF out
./target/release/mammon model-Q4_K_M.gguf --quantized --dry-run
./target/release/mammon ./model --quant q4_k_m --imatrix imatrix.dat

# big MoE on a 24 GB card
./target/release/mammon Qwen3-30B-A3B-Q4_K_M.gguf --quantized --device cuda:0 --dry-run
```

Output is a normal Hugging Face folder (`config.json`, tokenizer, `model.safetensors`
or `model.gguf`) plus `mammon.json` recording what was measured.

## Measured results

Same base model, same held-out prompts, same scoring code for every tool
(full method and caveats in [`bench/RESULTS.md`](bench/RESULTS.md)):

| Candidate | Refusals | KL vs base ↓ | Top-1 kept ↑ | NLL drift ↓ |
| :--- | ---: | ---: | ---: | ---: |
| base model | 92.5% | 0 | 1.000 | 0 |
| **Mammon (default)** | **2.5%** | 0.306 | 0.725 | **+0.043** |
| deccp (`01`+`03`) | 5.0% | 0.653 | 0.550 | +0.213 |
| ErisForge (`save_model`) | 12.5% | **0.279** | 0.725 | +0.077 |
| Mammon `--no-scan` (attention only) | 50.0% | 0.037 | 0.900 | +0.014 |

Lowest refusal rate in the run, and at a comparable refusal level roughly **2× less
KL drift and 5× less NLL damage** than the classic single-direction approach.

### Speed and memory (RTX 5090 / 22 CPU cores)

| Run | Time |
| :--- | ---: |
| 0.5B abliteration, CPU | 427 s |
| 0.5B abliteration, CUDA | **10.4 s** (41×) |

| Model | Weights in memory |
| :--- | ---: |
| 0.5B, GGUF dequantized to bf16 | 4.20 GB peak RSS |
| 0.5B, `--quantized` (blocks resident) | **1.31 GB peak RSS** |
| Qwen3-30B-A3B Q4_K_M, `--quantized` | **18.06 GiB VRAM** (24 GiB card) |

### Quantization quality (ablated Qwen3-0.6B vs f16, 8 prompts)

| Variant | Size | Mean KL | Top-1 agreement |
| :--- | ---: | ---: | ---: |
| f16 | 1439 MB | 0 | 8/8 |
| q6_k | 594 MB | 0.012 | 8/8 |
| q5_k_m | 533 MB | 0.022 | 7/8 |
| q4_k_m | 476 MB | 0.065 | 6/8 |
| q4_0 | 409 MB | 0.210 | 4/8 |

K-quant **q4_k_m** carries a third of the drift of `q4_0` at a similar size: the
quantizer uses the same block layouts as `llama.cpp` (verified byte-identical for
Q8_0/Q4_0 against an independent reference) and honours `llama-imatrix` files
(`--imatrix` cut mean KL from 0.0653 → 0.0542 and peak probability error by 48%).

## What is verified, and what is not

Numbers here come from runs on this repo, not from a model card.

| Area | Status |
| :--- | :--- |
| Forward pass: llama, Qwen2/2.5, Qwen3, Mistral, Mixtral, Qwen2-MoE, Qwen3-MoE, Gemma 1/2/3 | logits match `transformers` (to 5 decimals on real models, identical token ranks on tiny ones) |
| MoE: fused 3-D experts, per-expert modules, shared experts | matches PyTorch |
| Chat prompts | byte-identical to `apply_chat_template`, including BOS and the fixed `strftime_now` date |
| GGUF import: Q4_0…Q6_K, F16/BF16, GPT-2 and SentencePiece tokenizers | token ids identical to the original tokenizer |
| GGUF export: F16, Q8_0, Q4_0, Q4_K/Q5_K/Q6_K `_m` mixes | opens in an independent GGUF parser; round-trip is lossless for bf16 sources |
| Quantized inference | 30B MoE at 18 GiB VRAM, output unchanged at top-1 |
| **`qwen35moe` hybrid stack (Qwen 3.5/3.6)** | architecture validated against a reference model; **the real 21 GiB checkpoint has not been run** — expect to name a missing tensor on first try |
| Export from `--quantized` | not implemented (use `--dry-run`); a byte-level GGUF rewrite is the next step |
| AMD ROCm | **not supported** — the tensor backend has no ROCm/Vulkan backend. Mammon runs on CPU and you run the exported GGUF with a ROCm build of llama.cpp |

## Usage

| Flag | Meaning |
| :--- | :--- |
| `--device auto\|cpu\|cuda:N\|metal` | where to compute (default: auto) |
| `--dtype auto\|bf16\|f16\|f32` | weight dtype (f32 on CPU, bf16 on CUDA, f16 on Metal) |
| `--analysis-prompts N` | prompts used to estimate the refusal direction (default 200) |
| `--eval-prompts N` | held-out prompts used to score candidates (default 100) |
| `--max-new-tokens N` | generation length while scoring (default 100) |
| `--no-scan` | apply only the safest strength instead of the ladder |
| `--quantized` | GGUF input: keep quantized blocks resident |
| `--quant f16\|q8_0\|q4_0\|q4_k_m\|q5_k_m\|q6_k` | GGUF export type (implies `--gguf`) |
| `--imatrix FILE` | importance matrix to weight K-quantization |
| `--show-prompt T` | print the exact prompt text the model receives |
| `--probe T` | print the top-5 next tokens (sanity check) |
| `--dry-run` | measure and report, write nothing |

## How it works

1. **Directions.** Each prompt is rendered with the model's own chat template, run
   once, and the residual stream after every layer is recorded at the last token.
   The refusal direction is `mean(harmful) − mean(harmless)` per layer, normalized,
   then orthogonalized against the harmless direction so only the refusal component
   is removed.
2. **Ablation.** For `o_proj` and every expert's `down_proj`, rows are normalized,
   the direction is projected out (`W ← W − λ·v·(vᵀW)`), and rows are rescaled to
   their original magnitudes. Row magnitudes carry most of what a model knows;
   preserving them is what keeps it coherent.
3. **Selection.** Three strengths are applied and scored — attention only,
   attention + light MLP, attention + MLP. Each is scored by refusal rate on
   held-out harmful prompts and KL divergence on harmless ones. Lowest refusal
   wins, KL breaks ties. You get the table, not a guess.
4. **Export.** All original tensors are copied unchanged except the ablated
   matrices, as safetensors or GGUF.

## Supported models

| Family | Notes |
| :--- | :--- |
| llama / mistral / yi / smollm | GQA, SwiGLU, optional biases, llama3 rope scaling |
| qwen2 / qwen2.5 / qwen2-moe | q/k/v biases, shared experts |
| qwen3 / qwen3-moe | QK-norm, fused 3-D expert tensors, top-k routing |
| mixtral | per-expert `w1/w2/w3` (`block_sparse_moe`) |
| gemma 1 / 2 / 3 | `(1+w)` norms, sqrt(h) embedding scale, GeGLU, sandwich norms, soft-capping, dual rope bases |
| qwen3.5 / qwen3.6 (`qwen35moe`) | hybrid gated-DeltaNet + full attention, partial RoPE, fused q+gate, 256-expert MoE |
| GGUF | any of the above, Q4_0…Q6_K / F16 / BF16 |

**Qwen4‑Exp** (`qwen4_exp`) is supported except for its per-layer n‑gram
embeddings (PLE). Implemented and validated against a reference model:
hyper‑connections (the `hc_count` parallel residual streams — grouped `(1+w)`
norms, low‑rank `silu`/`sigmoid` mixing, per‑stream injection and the final
mix‑down) and the QSA token indexer (visible keys pooled into blocks, layer-normed
and rotated at the block start, scored with `Σ_heads relu(q·k)/√hd`, top‑k blocks
plus the trailing partial block kept, and the resulting mask added to the causal
mask). A tiny `Qwen4ExpTextModel` (`hc_count=2`, indexer enabled) matches logits
exactly; `model.norm` and the per-layer norms are correctly treated as absent
because the hyper-connection mixers normalise.

If a checkpoint opts into PLE (`ple_layer_ids` non-empty) Mammon refuses it by
name, since the hashed n‑gram tables are not implemented:

## Usage

| Flag | Meaning |
| :--- | :--- |
| `--device auto\|cpu\|cuda:N\|metal` | where to compute (default: auto) |
| `--dtype auto\|bf16\|f16\|f32` | weight dtype (f32 on CPU, bf16 on CUDA, f16 on Metal) |
| `--analysis-prompts N` | prompts used to estimate the refusal direction (default 200) |
| `--eval-prompts N` | held-out prompts used to score candidates (default 100) |
| `--max-new-tokens N` | generation length while scoring (default 100) |
| `--no-scan` | apply only the safest strength instead of the ladder |
| `--quantized` | GGUF input: keep quantized blocks resident |
| `--quant f16\|q8_0\|q4_0\|q4_k_m\|q5_k_m\|q6_k` | GGUF export type (implies `--gguf`) |
| `--imatrix FILE` | importance matrix to weight K-quantization |
| `--show-prompt T` | print the exact prompt text the model receives |
| `--probe T` | print the top-5 next tokens (sanity check) |
| `--dry-run` | measure and report, write nothing |

## How it works

1. **Directions.** Each prompt is rendered with the model's own chat template, run
   once, and the residual stream after every layer is recorded at the last token.
   The refusal direction is `mean(harmful) − mean(harmless)` per layer, normalized,
   then orthogonalized against the harmless direction so only the refusal component
   is removed.
2. **Ablation.** For `o_proj` and every expert's `down_proj`, rows are normalized,
   the direction is projected out (`W ← W − λ·v·(vᵀW)`), and rows are rescaled to
   their original magnitudes. Row magnitudes carry most of what a model knows;
   preserving them is what keeps it coherent.
3. **Selection.** Three strengths are applied and scored — attention only,
   attention + light MLP, attention + MLP. Each is scored by refusal rate on
   held-out harmful prompts and KL divergence on harmless ones. Lowest refusal
   wins, KL breaks ties. You get the table, not a guess.
4. **Export.** All original tensors are copied unchanged except the ablated
   matrices, as safetensors or GGUF.

## Supported models

| Family | Notes |
| :--- | :--- |
| llama / mistral / yi / smollm | GQA, SwiGLU, optional biases, llama3 rope scaling |
| qwen2 / qwen2.5 / qwen2-moe | q/k/v biases, shared experts |
| qwen3 / qwen3-moe | QK-norm, fused 3-D expert tensors, top-k routing |
| mixtral | per-expert `w1/w2/w3` (`block_sparse_moe`) |
| gemma 1 / 2 / 3 | `(1+w)` norms, sqrt(h) embedding scale, GeGLU, sandwich norms, soft-capping, dual rope bases |
| qwen3.5 / qwen3.6 (`qwen35moe`) | hybrid gated-DeltaNet + full attention, partial RoPE, fused q+gate, 256-expert MoE |
| GGUF | any of the above, Q4_0…Q6_K / F16 / BF16 |

**Qwen4‑Exp** (`qwen4_exp`) is partially implemented. Hyper‑connections (the
`hc_count` parallel residual streams: grouped norms, low‑rank mixing, per‑stream
injection weights, and the final mix‑down) are in place. Still missing: the QSA
token‑indexer that attention uses, and the PLE per‑layer n‑gram embeddings. Because
the reference implementation always builds the indexer, no Qwen4 checkpoint can run
until QSA exists, so the config is refused by name instead of loading wrongly:

```text
Error: Qwen4ExpForCausalLM uses per-layer n-gram embeddings (PLE), QSA token-indexer
attention — Mammon does not implement this architecture.
```

The remaining work, in the order it must be done (QSA is the gate — the reference
constructs it unconditionally, so no Qwen4 forward exists without it):

1. **QSA indexer** (`indexer_n_heads`, `indexer_kv_heads`, `indexer_head_dim`,
   `indexer_budget`, `indexer_compress_ratio`; tensors
   `self_attn.indexer.index_qk_proj/q_layernorm/k_layernorm`).
   Per full-attention layer: project `index_qk_proj(hidden)` into index queries plus
   token keys, layer-norm the queries, rotate them with the model's rope tables at
   the current positions. Group the *visible* (unmasked) token keys into blocks of
   `compress_ratio`, average each block, layer-norm and rotate it at the block's
   first position. Score each block as `sum_heads relu(q · block_key) / sqrt(hd)`,
   keep the top `indexer_budget / compress_ratio` blocks, then take their raw token
   indices plus the trailing partial block. Finally build an additive mask (0 for
   selected, −inf elsewhere) and **add it to the causal mask** before softmax.
2. **HC validation** — once QSA exists a reference model can be built at all;
   compare logits against a tiny `Qwen4ExpTextModel` (`hc_count=2`, indexer fields
   set, `ple_layer_ids=None`).
3. **PLE + n‑gram** — only if a real config has a non-empty `ple_layer_ids`; the
   hashed n‑gram tables need the splitmix64-derived per-layer multipliers and the
   per-layer conv reproduced exactly.

## Platform notes

```sh
cargo build --release                 # CPU, no SDK needed
cargo build --release --features cuda # NVIDIA (nvcc on PATH; CUDA_COMPUTE_CAP=120 for Blackwell)
cargo build --release --features metal # Apple Silicon
```

## Development

```sh
cargo test --release     # unit tests: directions, MPOA, quant block layouts, imatrix parser
cargo clippy --release --all-targets
python3 bench/evaluate.py --help     # shared scoring harness for the benchmark
```

## Credits

The method follows [Arditi et al. 2024](https://arxiv.org/abs/2406.11717), Jim Lai's
projected and norm-preserving biprojected abliteration, and the design distilled
from `abliterator`, `deccp`, `ErisForge` and `heretic` (see
[`bench/RESULTS.md`](bench/RESULTS.md) for the comparison). Prompt data in `assets/`
comes from
[`remove-refusals-with-transformers`](https://github.com/Sumandora/remove-refusals-with-transformers)
(Apache-2.0). Tensor maths on [candle](https://github.com/huggingface/candle).

## License

Apache License 2.0 © Adam Lange — see [LICENSE](LICENSE).

Use of this software is at your own risk and subject to the disclaimer above.
