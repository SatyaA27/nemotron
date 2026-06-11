#!/usr/bin/env python3
from __future__ import annotations


def main() -> int:
    import torch

    logits = torch.randn(1, 4, 7)
    labels = torch.tensor([[5, -100, 3, 1]])
    mask_bool = labels != -100
    safe_labels = labels.masked_fill(~mask_bool, 0)
    gathered = torch.log_softmax(logits, dim=-1).gather(2, safe_labels.unsqueeze(-1)).squeeze(-1)
    assert gathered.shape == labels.shape
    assert torch.isfinite(gathered[mask_bool]).all()
    print("OK training smoke: masked labels are replaced before gather")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
