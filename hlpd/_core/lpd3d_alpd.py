"""hlpd._core.lpd3d_alpd -- extracted from the research module `lpd3d_alpd.py` (2026-12-16);
code verbatim, comments and docstrings removed.
Only the parts on the inference path are kept: ALPD3D, DualBlock, PDHGDual, PDHGPrimal, PrimalBlock, centre_weights.
Copyright (c) 2026 The University of Wyoming. MIT licence (see LICENSE)."""
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
N_ITER   = 10
N_DUAL   = 1
N_PRIMAL = 4
WIDTH    = 32
K_DUAL   = 5
K_PRIMAL = 3
CHUNK    = 256


class DualBlock(nn.Module):
    def __init__(self, n_dual=N_DUAL, w=WIDTH, k=K_DUAL, chunk=CHUNK, act=True):
        super().__init__()
        self.chunk = chunk
        p = (k - 1) // 2
        A = (lambda c: nn.PReLU(c)) if act else (lambda c: nn.Identity())
        self.net = nn.Sequential(
            nn.Conv2d(n_dual + 2, w, k, padding=p), A(w),
            nn.Conv2d(w, w, k, padding=p), A(w),
            nn.Conv2d(w, n_dual, k, padding=p))

    def forward(self, h, g, af):
        x = torch.cat([h, g, af], 1)
        b, c, V, U, R = x.shape
        x2 = x.permute(0, 2, 1, 3, 4).reshape(b * V, c, U, R)
        y = torch.cat([checkpoint(self.net, s, use_reentrant=False)
                       for s in x2.split(self.chunk, 0)], 0)
        y = y.reshape(b, V, -1, U, R).permute(0, 2, 1, 3, 4)
        return h + y


class PrimalBlock(nn.Module):
    def __init__(self, n_primal=N_PRIMAL, w=WIDTH, k=K_PRIMAL, act=True):
        super().__init__()
        p = (k - 1) // 2
        A = (lambda c: nn.PReLU(c)) if act else (lambda c: nn.Identity())
        self.net = nn.Sequential(
            nn.Conv3d(n_primal + 2, w, k, padding=p), A(w),
            nn.Conv3d(w, w, k, padding=p), A(w),
            nn.Conv3d(w, n_primal, k, padding=p))

    def forward(self, f, ath, wface):
        return f + self.net(torch.cat([f, ath, wface], 1))


class PDHGDual(nn.Module):
    def forward(self, h, g, af, sigma):
        return (h + af - sigma * g) / (1.0 + sigma)


class PDHGPrimal(nn.Module):
    def __init__(self, wface_z, lam, dz, tau=None):
        super().__init__()
        import numpy as np
        nz = len(wface_z)
        D = np.zeros((nz, nz), dtype=np.float64)
        for k in range(nz - 1):
            D[k, k], D[k, k + 1] = -1.0 / dz, 1.0 / dz
        W2 = np.diag(np.asarray(wface_z, dtype=np.float64) ** 2)
        self.lam = float(lam)
        self.register_buffer("DtW2D", torch.from_numpy((D.T @ W2 @ D).astype(np.float32)))
        self.register_buffer("I", torch.eye(nz, dtype=torch.float32))

    def forward(self, f, ath, wface, tau):
        if tau.dim() == 0:
            A = self.I + tau * self.lam * self.DtW2D
        else:
            A = self.I + self.lam * tau[:, None] * self.DtW2D
        P = torch.linalg.inv(A)
        return torch.einsum("kj,bcxyj->bcxyk", P.to(f.dtype), f - ath)


class ALPD3D(nn.Module):
    def __init__(self, n_iter=N_ITER, n_primal=N_PRIMAL, n_dual=N_DUAL,
                 sigma=0.01, tau=0.01, skeleton=False, wface_z=None,
                 lam=4000.0, dz=1.0, learn_steps=True, theta=0.0, linear=False,
                 z_steps=0):
        super().__init__()
        self.n_iter, self.n_primal, self.n_dual = n_iter, n_primal, n_dual
        self.skeleton, self.theta = skeleton, float(theta)
        if skeleton:
            if wface_z is None:
                raise ValueError("skeleton mode needs wface_z (the z profile)")
            self.dual = nn.ModuleList(PDHGDual() for _ in range(n_iter))
            self.primal = nn.ModuleList(
                PDHGPrimal(wface_z, lam, dz, tau) for _ in range(n_iter))
        else:
            act = not linear
            self.dual = nn.ModuleList(DualBlock(n_dual, act=act)
                                      for _ in range(n_iter))
            self.primal = nn.ModuleList(PrimalBlock(n_primal, act=act)
                                        for _ in range(n_iter))
        self.sigma = nn.Parameter(sigma * torch.ones(n_iter),
                                  requires_grad=learn_steps)
        self.tau = nn.Parameter(
            tau * torch.ones((n_iter, z_steps) if z_steps else (n_iter,)),
            requires_grad=learn_steps)
        if not skeleton and self.theta > 0:
            self.theta_l = nn.Parameter(self.theta * torch.ones(n_iter))

    def _step_x(self, i, f, fp, h, g, wface, fwd, adj):
        th = self.theta if self.skeleton else self.theta_l[i]
        ch = 1 if self.n_primal > 1 else 0
        fbar = f + th * (f - fp)
        af = fwd(fbar[:, ch:ch + 1].float()) * self.sigma[i]
        if self.skeleton:
            h = self.dual[i](h, g, af, self.sigma[i])
            ath = adj(h[:, 0:1].float()) * self.tau[i]
            fn = self.primal[i](f, ath, wface, self.tau[i])
        else:
            h = self.dual[i](h, g, af)
            ath = adj(h[:, 0:1].float()) * self.tau[i]
            fn = self.primal[i](f, ath, wface)
        return fn, f, h

    def _step(self, i, f, h, g, wface, fwd, adj):
        ch = 1 if self.n_primal > 1 else 0
        af = fwd(f[:, ch:ch + 1].float()) * self.sigma[i]
        h = (self.dual[i](h, g, af, self.sigma[i]) if self.skeleton
             else self.dual[i](h, g, af))
        ath = adj(h[:, 0:1].float()) * self.tau[i]
        f = (self.primal[i](f, ath, wface, self.tau[i]) if self.skeleton
             else self.primal[i](f, ath, wface))
        return f, h

    def forward(self, g, x0, wface, fwd, adj):
        f = x0.repeat(1, self.n_primal, 1, 1, 1)
        h = g.new_zeros((g.shape[0], self.n_dual) + g.shape[2:])
        if self.theta > 0:
            fp = f
            for i in range(self.n_iter):
                f, fp, h = checkpoint(self._step_x, i, f, fp, h, g, wface,
                                      fwd, adj, use_reentrant=False)
            return f[:, 0:1]
        for i in range(self.n_iter):
            f, h = checkpoint(self._step, i, f, h, g, wface, fwd, adj,
                              use_reentrant=False)
        return f[:, 0:1]


def centre_weights(nz, surround=0.2):
    import numpy as np
    c = (int(nz) - 1) / 2.0
    d = np.abs(np.arange(int(nz)) - c) / max(c, 1e-9)
    k = (1.0 - (1.0 - float(surround)) * d).astype(np.float32)
    return (k / k.mean()).astype(np.float32)
