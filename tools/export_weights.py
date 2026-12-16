"""Training checkpoint -> ReScene weight file for inference.py.

  python tools/export_weights.py --ckpt step_1500.pt --out rescene_14b.safetensors

A training checkpoint also holds the optimiser state and is read through pickle, so run this only on checkpoints you made yourself.
The weight file keeps what inference needs: the LoRA factors, the control module (`ctp.*`), the full VACE self-attention weights and the
model configuration.  A .safetensors output stores the configuration as JSON metadata; a .pt output is a plain {"state", "cfg"} dict."""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from rescene import sampler as S  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="export the inference weights of a ReScene training checkpoint")
    ap.add_argument("--ckpt", required=True, help="training checkpoint (.pt with the keys 'state' and 'cfg')")
    ap.add_argument("--out", required=True, help="output weight file (.safetensors or .pt)")
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or not isinstance(ck.get("state"), dict):
        raise SystemExit(f"{a.ckpt}: no 'state' dict inside")
    if not isinstance(ck.get("cfg"), dict):
        raise SystemExit(f"{a.ckpt}: no 'cfg' dict inside (the model configuration is needed to rebuild the control module)")
    state = {k: v for k, v in ck["state"].items() if torch.is_tensor(v)}
    S.write_weights(a.out, state, ck["cfg"])
    n = sum(v.numel() for v in state.values())
    print(f"{len(state)} tensors, {n / 1e6:.1f} M values, LoRA rank {S.lora_rank_of(state)} -> {a.out} "
          f"({os.path.getsize(a.out) / 2 ** 30:.2f} GiB)")


if __name__ == "__main__":
    main()
