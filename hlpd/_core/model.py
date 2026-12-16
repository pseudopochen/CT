"""hlpd._core.model -- extracted from the research module `bench_slab_vram2.py` (2026-12-16);
code verbatim, comments and docstrings removed.
Only the parts on the inference path are kept: CH, DualBlock, LPD3D, PrimalBlock, Step.
Copyright (c) 2026 The University of Wyoming. MIT licence (see LICENSE)."""
import os
import subprocess
import numpy as np
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
import odl
import odl.applications.tomo as odl_tomo
from odl.contrib.torch import OperatorModule
SLAB = 20
FLIP_U, V_FLIP = True, True
CH, WIDTH, N_ITER, CHUNK = 5, 32, 5, 256


class DualBlock(nn.Module):
    def __init__(self, mode, ch=CH, w=WIDTH, chunk=CHUNK):
        super().__init__()
        self.mode, self.chunk = mode, chunk
        Conv = nn.Conv3d if mode == "conv3d" else nn.Conv2d
        self.net = nn.Sequential(
            Conv(ch + 2, w, 3, padding=1), nn.PReLU(),
            Conv(w, w, 3, padding=1), nn.PReLU(),
            Conv(w, ch, 3, padding=1))

    def forward(self, h, fp, g):
        x = torch.cat([h, fp, g], 1)
        if self.mode == "conv3d":
            return h + self.net(x)
        b, C, V, U, R = x.shape
        x2 = x.permute(0, 2, 1, 3, 4).reshape(b * V, C, U, R)
        if self.mode == "conv2d":
            y = self.net(x2)
        else:
            y = torch.cat([checkpoint(self.net, c, use_reentrant=False)
                           for c in x2.split(self.chunk, 0)], 0)
        y = y.reshape(b, V, -1, U, R).permute(0, 2, 1, 3, 4)
        return h + y


class PrimalBlock(nn.Module):
    def __init__(self, ch=CH, w=WIDTH):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(ch + 1, w, 3, padding=1), nn.PReLU(),
            nn.Conv3d(w, w, 3, padding=1), nn.PReLU(),
            nn.Conv3d(w, ch, 3, padding=1))

    def forward(self, f, ha):
        return f + self.net(torch.cat([f, ha], 1))


class Step(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.dual = DualBlock(mode)
        self.primal = PrimalBlock()

    def forward(self, f, h, g, fwd, adj):
        fp = fwd(f[:, 1:2].float())
        h = self.dual(h, fp, g)
        ha = adj(h[:, 0:1].float())
        f = self.primal(f, ha)
        return f, h


class LPD3D(nn.Module):
    def __init__(self, mode, n_iter=N_ITER):
        super().__init__()
        self.steps = nn.ModuleList([Step(mode) for _ in range(n_iter)])

    def forward(self, g, f0, h0, fwd, adj):
        f, h = f0, h0
        for st in self.steps:
            f, h = checkpoint(st, f, h, g, fwd, adj, use_reentrant=False)
        return f[:, 0:1]
