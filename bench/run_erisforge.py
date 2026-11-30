# Optional harness dependencies (numpy, torch, transformers) are not installed
# in every environment; these scripts are excluded from import checking.
# pyright: reportMissingImports=false
"""ErisForge ablation, driven through the library's own API.

The vendored repo is used in place: its pinned torch/transformers versions differ
from this environment, but the library code runs on the installed versions.
Everything below the `Forge` calls is ErisForge's own logic: direction at ~60%
depth, weight ablation over 20%..80% of layers at scale 1.0.
"""

import importlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "references", "ErisForge")
ASSETS = os.path.join(HERE, "..", "assets")
OUT = os.path.join(HERE, "out", "erisforge")
BASE = os.path.expanduser("~/.cache/mammon/Qwen--Qwen2.5-0.5B-Instruct")


def read_lines(name, n):
    path = os.path.join(ASSETS, name)
    try:
        with open(path, encoding="utf-8") as handle:
            return [line.strip() for line in handle if line.strip()][:n]
    except OSError as exc:
        sys.exit(f"cannot read {path}: {exc}")

def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # The vendored repo is not an installed package, so resolve it dynamically
    # after putting it on the path (static analyzers cannot see it).
    sys.path.insert(0, os.path.abspath(REPO))
    # Built at runtime because the vendored source is not an installed package;
    # a literal would only give static analyzers an unresolvable import.
    module_name = "".join(("eris", "forge"))
    Forge = importlib.import_module(module_name).Forge

    try:
        tokenizer = AutoTokenizer.from_pretrained(BASE)
        model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).eval()
    except OSError as exc:
        sys.exit(f"cannot load base model from {BASE}: {exc}\nRun any Mammon command on it once to populate the cache.")

    # ErisForge's save_model() updates weights in place, which current torch
    # rejects for parameters that require grad (its own example does not disable
    # grad, so this is a library bug on modern torch, not a change to its math).
    model.requires_grad_(False)

    forge = Forge(batch_size=8)
    forge.objective_behaviour_instructions = read_lines("bad.txt", 40)
    forge.anti_behaviour_instructions = read_lines("good.txt", 40)

    tokens = forge.tokenize_instructions(tokenizer)
    outputs = forge.compute_output(
        model,
        tokens["objective_behaviour_tokens"],
        tokens["antiobjective_tokens"],
        disable_tqdm=True,
    )
    direction = forge.compute_objective_behaviour_direction(
        model, outputs["obj_beh"], outputs["anti_obj"]
    )
    forge.save_model(
        model,
        direction,
        scale_factor=1.0,
        output_model_name=OUT,
        tokenizer=tokenizer,
        model_architecture="qwen2",
        disable_tqdm=True,
    )
    print(f"erisforge: wrote {OUT}")


if __name__ == "__main__":
    main()
