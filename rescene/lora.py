"""LoRA wrapper of a frozen nn.Linear:  y = base(x) + (alpha / rank) * x A^T B^T   (B zero-init, so the wrapped layer starts unchanged)"""
import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base, rank=32, alpha=32.0):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.empty(rank, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, x):
        y = self.base(x)
        return y + (x.to(self.A.dtype) @ self.A.t() @ self.B.t()).to(y.dtype) * self.scale
