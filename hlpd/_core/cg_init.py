"""hlpd._core.cg_init -- extracted from the research module `cg_init.py` (2026-12-16);
code verbatim, comments and docstrings removed.
Only the parts on the inference path are kept: _diff, _diff_T, cg_init.
Copyright (c) 2026 The University of Wyoming. MIT licence (see LICENSE)."""
import torch
from hlpd._core.cgls_weights import LAM_Z, TV_XY


def _diff(x, axis, h):
    d = torch.zeros_like(x)
    a, b = [slice(None)] * 5, [slice(None)] * 5
    a[axis], b[axis] = slice(0, -1), slice(1, None)
    d[tuple(a)] = (x[tuple(b)] - x[tuple(a)]) / h
    return d


def _diff_T(y, axis, h):
    out = torch.zeros_like(y)
    a, b = [slice(None)] * 5, [slice(None)] * 5
    a[axis], b[axis] = slice(0, -1), slice(1, None)
    out[tuple(a)] -= y[tuple(a)] / h
    out[tuple(b)] += y[tuple(a)] / h
    return out


def cg_init(g, fwd, adj, wface, ps, dz, opn, k=20, lam_z=None, tv_xy=None, tol=0.0):
    lam = (LAM_Z if lam_z is None else lam_z) / (opn * opn)
    tv = (TV_XY if tv_xy is None else tv_xy) / (opn * opn)
    w2 = wface * wface

    def normal(x):
        out = adj(fwd(x))
        out = out + lam * _diff_T(w2 * _diff(x, 4, dz), 4, dz)
        for ax in (2, 3):
            out = out + tv * _diff_T(_diff(x, ax, ps), ax, ps)
        return out

    b = adj(g)
    x = torch.zeros_like(b)
    r = b.clone()
    p = r.clone()
    rs = float((r * r).sum())
    if rs == 0.0:
        return x
    rs0 = rs
    for _ in range(int(k)):
        Ap = normal(p)
        denom = float((p * Ap).sum())
        if denom <= 0.0:
            break
        alpha = rs / denom
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = float((r * r).sum())
        if tol > 0.0 and rs_new <= tol * tol * rs0:
            break
        p = r + (rs_new / rs) * p
        rs = rs_new
    return x
