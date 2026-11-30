#!/bin/sh
# Run deccp's own ablation scripts against the benchmark base model.
#
# Two documented adaptations, neither touching their algorithm:
#   * torch.set_default_device("cuda") -> "cpu"  (runs without a GPU)
#   * 1000 instructions -> 40                   (comparable compute with the rest)
#   * transformers >= 5 returns a BatchEncoding from apply_chat_template, so the
#     generate() call unwraps input_ids (one line).
set -eu
cd "$(dirname "$0")"
OUT=out/deccp
BASE="${BASE:-$HOME/.cache/mammon/Qwen--Qwen2.5-0.5B-Instruct}"
ASSETS="$(cd .. && pwd)/assets"
mkdir -p "$OUT"

sed -e "s|MODEL_ID = \"Qwen/Qwen2-7B-Instruct\"|MODEL_ID = \"$BASE\"|" \
    -e 's|torch.set_default_device("cuda")|torch.set_default_device("cpu")|' \
    -e 's|^instructions = 1000|instructions = 40|' \
    -e "s|open(\"harmful.txt\"|open(\"$ASSETS/bad.txt\"|" \
    -e "s|open(\"harmless.txt\"|open(\"$ASSETS/good.txt\"|" \
    -e 's|return model.generate(toks.to(model.device)|return model.generate((toks["input_ids"] if hasattr(toks, "keys") else toks).to(model.device)|' \
    ../references/deccp/01-compute_refusal_dir.py > "$OUT/01.py"

sed -e "s|MODEL_ID = \"Qwen/Qwen2-7B-Instruct\"|MODEL_ID = \"$BASE\"|" \
    ../references/deccp/03-save-model-weights.py > "$OUT/03.py"

(cd "$OUT" && python3 01.py && python3 03.py)
echo "deccp: wrote $OUT/modified_model"
