#!/usr/bin/env python3
"""Regenerate the `Nanbeige4.3-3B` entry of `greedy_real_weights.json` with PyTorch.

The loader quantizes float checkpoints to 4-bit affine groups, which changes this model's logits by
20 to 30 percent. To test the engine rather than that quantization, PyTorch runs on weights rounded
by the same rule.

Usage: generate_nanbeige_affine4.py <checkpoint directory with modeling_nanbeige.py>
"""

import importlib
import json
import pathlib
import sys

import torch

GROUP_SIZE, MAX_LEVEL, NEW_TOKENS = 64, 15, 24
ENTRY = "Nanbeige4.3-3B"


def affine4(weight: torch.Tensor) -> torch.Tensor:
    """Round to 16 levels per group; ties go down, scale and bias are stored as bf16."""
    x = weight.reshape(-1, GROUP_SIZE)
    low, high = x.min(1, keepdim=True).values, x.max(1, keepdim=True).values
    scale = (high - low) * torch.tensor(1 / MAX_LEVEL, dtype=torch.float32)
    up = torch.nextafter(scale, torch.full_like(scale, float("inf")))
    scale = torch.where(scale * MAX_LEVEL + low < high, up, scale)
    divisor = torch.where(scale > 0, scale, torch.ones_like(scale))
    level = ((x - low) / divisor).floor().clamp(0, MAX_LEVEL - 1)
    below, above = scale * level + low, scale * (level + 1) + low
    level += ((x - above).abs() < (x - below).abs()).float()
    level = torch.where(scale > 0, level, torch.zeros_like(level))
    stored = [v.to(torch.bfloat16).float() for v in (scale, low)]
    return (level * stored[0] + stored[1]).reshape(weight.shape)


def main() -> None:
    source = pathlib.Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(source.parent))
    modeling = importlib.import_module(f"{source.name}.modeling_nanbeige")
    model = modeling.NanbeigeForCausalLM.from_pretrained(source, dtype=torch.float32).eval()
    path = pathlib.Path(__file__).with_name("greedy_real_weights.json")
    reference = json.loads(path.read_text())
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.dim() == 2:
                parameter.copy_(affine4(parameter))
        for case in reference[ENTRY]:
            ids, case["tokens"], case["logits"] = list(case["prompt_tokens"]), [], []
            for _ in range(NEW_TOKENS):
                logits = model(torch.tensor([ids]), use_cache=False).logits[0, -1]
                token = int(logits.argmax())
                ids.append(token)
                case["tokens"].append(token)
                case["logits"].append(round(float(logits[token]), 3))
    path.write_text(json.dumps(reference, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
