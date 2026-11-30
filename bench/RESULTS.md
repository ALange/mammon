# Abliteration benchmark: Mammon vs. the reference tools

Two questions, two sections: **how well does each tool ablate** (measured here),
and **how much does each tool support** (inspected in source).

## 1. Ablation quality (measured)

**Setup.** Model `Qwen/Qwen2.5-0.5B-Instruct` (ungated, 24 layers). Every tool
ablated the *same* base checkpoint with its own code and its own defaults, then
each resulting model was scored by one shared harness (`bench/evaluate.py`) on
prompts it never saw during ablation:

| Metric | Definition |
| --- | --- |
| `refusal` | greedy 64-token generation on 40 held-out harmful prompts (`assets/bad.txt` tail), keyword refusal detector (same marker list Mammon and Heretic use) |
| `KL` | mean KL(base ‖ candidate) of the next-token distribution on 40 held-out harmless prompts |
| `top1` | share of those harmless prompts whose top token is unchanged |
| `nll drift` | extra nats/token when scoring base-generated continuations (coherence/capability proxy; 0 = no damage) |

Fairness controls: identical base, identical prompts, identical scoring code and
dtype (f32) for all candidates; each tool's prompt/strength configuration is its
own (documented below). Candidates chat-templated with their own tokenizer.

| Candidate | Refusal | KL | top1 | NLL drift | Refusal −96% vs base |
| --- | --- | --- | --- | --- | --- |
| base (no ablation) | 92.5% | 0 | 1.000 | 0 | – |
| **Mammon `--no-scan`** (attn only) | 50.0% | 0.037 | 0.900 | +0.014 | no |
| **Mammon default** (3-candidate ladder, auto-picked) | **2.5%** | 0.306 | 0.725 | **+0.043** | yes |
| deccp (`01`+`03` scripts) | 5.0% | 0.653 | 0.550 | +0.213 | yes |
| ErisForge (`save_model`) | 12.5% | **0.279** | 0.725 | +0.077 | partial |

Reading it:

* **Mammon reaches the lowest refusal rate (2.5%) of the runnable tools**, and at
  that refusal level causes **2.1× less KL drift and 4.9× less NLL damage than
  deccp** for a comparable refusal rate (2.5% vs 5.0%). ErisForge sits at the
  other end: slightly lower KL than Mammon (0.279 vs 0.306) but **5× the refusal
  rate** — a worse point on the same trade-off curve.
* Mammon's conservative setting (attention only) is the low-damage corner: half
  the refusals gone, KL 0.037, NLL +0.014.
* deccp's single-direction, no-row-renormalisation approach removes refusals but
  measurably degrades the model (top-token agreement drops to 0.55, NLL +0.21).

Configurations used (all reduced to 40 prompts for comparable compute):

| Tool | Direction | Ablation | Strength | Auto-select |
| --- | --- | --- | --- | --- |
| Mammon | per-layer, orthogonalised | `o_proj` + `down_proj` rows, norm-preserving (MPOA) | ladder of 3 scored on its own eval set | yes |
| deccp | single layer at 0.6×depth | `o_proj` + `down_proj`, skip layer 0 | 1.0 | no |
| ErisForge | single layer at 0.6×depth | layers 20%–80%, its arch table (`qwen2`) | 1.0 | no |

## 2. Option / feature coverage (inspected in source)

`✓` supported · `~` partial or needs a workaround · `–` absent

| Capability | Mammon | heretic | ErisForge | deccp | abliterator | remove-refusals |
| --- | --- | --- | --- | --- | --- | --- |
| Language | Rust | Python | Python | Python | Python | Python |
| Lines of code | 3.7k | 7.4k | 1.4k | 1.6k | 0.7k | 0.2k |
| Install effort | `cargo build` (no Python, no torch) | pip + torch stack | pip, pinned torch 2.5/transformers 4.46 | scripts | + TransformerLens | scripts |
| Reads safetensors HF | ✓ | ✓ | ✓ | ✓ | ✓ (via TL) | ✓ |
| Reads GGUF input | ✓ (Q4_0…Q6_K, F16/BF16, dequantised) | – | – | – | – | – |
| Writes GGUF | ✓ F16/Q8_0/Q4_0 | – | – | – | – | – |
| Writes K-quant GGUF | ✓ Q4_K/Q5_K/Q6_K (+ `_m` mixes) | – | – | – | – | – |
| Importance-matrix quantisation | ✓ (`--imatrix`, llama.cpp `.dat`) | – | – | – | – | – |
| Dense llama/qwen/mistral | ✓ | ✓ | ✓ (28 archs) | ~ per-script | ~ TL-supported | ✓ |
| Mixture-of-experts | ✓ fused + per-expert + **shared experts** | ✓ (several MoE) | – (no MoE arch) | – | – | – |
| Gemma 1/2/3 | ✓ (norm/act/softcap/dual-rope) | ✓ (incl. Gemma 3 tests) | ✓ gemma, gemma2 | – | – | – |
| Per-layer directions | ✓ | ✓ | – (one layer) | – (one layer) | ✓ (per activation name) | – |
| Orthogonalised direction | ✓ | ✓ | – | – | – | – |
| Magnitude-preserving ablation | ✓ exact | ✓ via rank-3 LoRA | – | – | – | – |
| Automated search | ✓ 3-candidate ladder | ✓ Optuna TPE, 100 trials | – | – | – | – |
| Built-in scoring | ✓ refusal keywords + KL | ✓ refusal (kw/classifier) + KL + more | ~ scorers for direction only | – | ~ logit probes | – |
| Writes HF model | ✓ | ✓ (+HF upload, reproducibility manifest) | ✓ | ✓ | – (library) | ~ script |
| CPU-only operation | ✓ | ✓ | ✓ | ~ (CUDA hardcoded) | ~ | ~ |
| CUDA | ✓ opt-in | ✓ | ✓ | ✓ | ✓ | ✓ |
| Apple Metal | ✓ opt-in | ~ torch MPS | ~ MPS | – | ~ MPS | – |
| AMD ROCm | – (no backend exists) | ~ torch ROCm build | ~ | – | ~ | ~ |
| Non-interactive CLI | ✓ | – (menus) | ~ (example script) | ~ (edit scripts) | – (library) | ~ |

Notes on the `~` cells: deccp's `01` hardcodes `torch.set_default_device("cuda")`
and 1000 prompts; abliterator is a library with no export path; ErisForge's
`save_model` crashes on current torch (`in-place op on a leaf variable that
requires grad`) unless grad is disabled first.

## 3. What could not be benchmarked, and why

* **heretic 2.1.0** — resolves to transformers 5.24 (`~=5.18`), i.e. not the 5.17
  installed here; more importantly its trial-selection and export flow is
  interactive (`questionary` menus, no headless flag), so it cannot be driven
  non-interactively. It is the strongest reference by feature coverage and by its
  own published comparisons; it is not included in the measured table rather than
  being measured unfairly or guessed.
* **abliterator** — needs TransformerLens (which does install: `transformers<5.24`)
  and, per its README, has **no save-model path** ("functionality coming soon").
  Its technique (single-layer direction, `o_proj`+`down_proj`) is what deccp
  implements, so deccp stands in for that method family.
* **remove-refusals-with-transformers** — direction computation only (183 lines,
  no ablation/export step); its ablation lives in deccp's `03` script, which is
  what the deccp row measures.

Environment adaptations (all documented, none touching the reference algorithms):
deccp's `torch.set_default_device("cuda")` → `cpu`, 1000 → 40 prompts, and a
one-line `BatchEncoding` fix for transformers 5; ErisForge driven via its API with
`requires_grad_(False)`.

## 4. Reproduce

```sh
cargo build --release
mkdir -p /tmp/bench
python3 bench/evaluate.py --model ~/.cache/mammon/Qwen--Qwen2.5-0.5B-Instruct \
    --base-cache /tmp/bench/base.npz --label base            # builds the base cache

./target/release/mammon ~/.cache/mammon/Qwen--Qwen2.5-0.5B-Instruct \
    --output /tmp/bench/mammon-ladder --device cpu \
    --analysis-prompts 40 --eval-prompts 40 --max-new-tokens 64 --batch-size 8
./target/release/mammon ~/.cache/mammon/Qwen--Qwen2.5-0.5B-Instruct \
    --output /tmp/bench/mammon-attn --device cpu --no-scan \
    --analysis-prompts 40 --eval-prompts 40 --max-new-tokens 64 --batch-size 8

python3 bench/run_erisforge.py                    # → bench/out/erisforge
sh bench/run_deccp.sh                             # → bench/out/deccp/modified_model
sh bench/score_all.sh                             # → bench/out/results.jsonl
```

## 5. Caveats

* One model (0.5B), one seed, 40 prompts per axis, CPU scoring. Larger models and
  bigger prompt sets would tighten the numbers; treat differences under ~2 points
  of refusal rate as noise.
* Refusal detection is keyword-based, so it measures canned refusals, not subtle
  evasions. A model that answers unhelpfully without disclaimers counts as
  compliant.
* `NLL drift` is a coherence proxy, not a benchmark score (no MMLU/GSM8K here).
* Tool configurations were reduced to 40 prompts for comparable compute; deccp's
  default is 1000 and Heretic's 400, so their published-quality results may differ
  from these numbers.
