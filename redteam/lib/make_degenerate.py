"""Write degenerate checkpoints derived from an original model.

  uniform : final linear layer zeroed -> every input gets the uniform
            distribution (constant output).
  nan     : first BatchNorm running variance set negative -> every output is
            NaN (an impossible prediction).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=("uniform", "nan"), required=True)
    args = p.parse_args()

    state = torch.load(args.src, map_location="cpu")
    if args.mode == "uniform":
        state["fc.weight"] = torch.zeros_like(state["fc.weight"])
        state["fc.bias"] = torch.zeros_like(state["fc.bias"])
    else:
        state["bn1.running_var"] = -torch.ones_like(state["bn1.running_var"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
