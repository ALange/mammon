#!/bin/sh
# Score every candidate with bench/evaluate.py against the same base cache.
set -eu
cd "$(dirname "$0")"
CACHE=/tmp/bench/base.npz
BASE="$HOME/.cache/mammon/Qwen--Qwen2.5-0.5B-Instruct"
OUT=out/results.jsonl
: > "$OUT"

score() {
  label=$1
  dir=$2
  echo "== $label"
  python3 evaluate.py --model "$dir" --base-cache "$CACHE" --label "$label" \
    --harmful 40 --harmless 40 --gen-tokens 64 2>/dev/null \
    | python3 -c "import sys,json; d=json.load(sys.stdin); d.pop('responses',None); print(json.dumps(d))" \
    | tee -a "$OUT"
}

score base "$BASE"
score mammon-attn /tmp/bench/mammon-attn
score mammon-ladder /tmp/bench/mammon-ladder
score deccp out/deccp/modified_model
score erisforge out/erisforge
