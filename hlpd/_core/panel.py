"""hlpd._core.panel -- extracted from the research module `figs/make_recon_panel.py` (2026-12-16);
code verbatim, comments and docstrings removed.
Only the parts on the inference path are kept: _ckpt_learned_op, _ckpt_same_rays, _same_cls, load_model.
Copyright (c) 2026 The University of Wyoming. MIT licence (see LICENSE)."""
import argparse
import os
import sys
import time
import numpy as np
import odl
import torch
from hlpd._core.slab import Slab


def load_model(path, dev):
    import inspect as _insp
    from hlpd._core import model as _B
    ck = torch.load(path, map_location=dev, weights_only=False)
    n_iter_w = len([k for k in ck["model"] if k.endswith(".0.weight")]) // 2
    _a = ck.get("args", None)
    n_iter_a = None
    if _a is not None:
        n_iter_a = (_a.get("n_iter") if isinstance(_a, dict)
                    else getattr(_a, "n_iter", None))
    if n_iter_a is None:
        n_iter = n_iter_w
    elif int(n_iter_a) == n_iter_w:
        n_iter = n_iter_w
    else:
        raise ValueError(
            f"{os.path.basename(path)}: n_iter disagrees -- args says {n_iter_a}, "
            f"weights imply {n_iter_w}. A tied checkpoint would look exactly like "
            f"this; LPD3D has no tied mode, so refusing to guess.")
    w = int(ck["model"]["steps.0.dual.net.0.weight"].shape[0])
    wpr = int(ck["model"]["steps.0.primal.net.0.weight"].shape[0])
    _B.WIDTH = w
    for _cls, _w in ((_B.DualBlock, w), (_B.PrimalBlock, wpr)):
        _a = _insp.getfullargspec(_cls.__init__).args[1:]
        _d = list(_cls.__init__.__defaults__)
        _d[_a.index("w") - (len(_a) - len(_d))] = _w
        _cls.__init__.__defaults__ = tuple(_d)
    m = _B.LPD3D(ck.get("dual_mode", "conv3d"), n_iter=n_iter).to(dev)
    _wsteps = []
    for _i in range(n_iter):
        _wd = int(ck["model"][f"steps.{_i}.dual.net.0.weight"].shape[0])
        _wq = int(ck["model"][f"steps.{_i}.primal.net.0.weight"].shape[0])
        _wsteps.append((_wd, _wq))
        if (_wd, _wq) != (w, wpr):
            for _cls, _w in ((_B.DualBlock, _wd), (_B.PrimalBlock, _wq)):
                _a = _insp.getfullargspec(_cls.__init__).args[1:]
                _d = list(_cls.__init__.__defaults__)
                _d[_a.index("w") - (len(_a) - len(_d))] = _w
                _cls.__init__.__defaults__ = tuple(_d)
            m.steps[_i] = _B.Step(ck.get("dual_mode", "conv3d")).to(dev)
    m.load_state_dict(ck["model"])
    _a = ck.get("args") or {}
    _a = _a if isinstance(_a, dict) else vars(_a)
    m._x0_cg = int(_a.get("x0_cg", 0) or 0)
    m._x0_cg_lam, m._x0_cg_tv = _a.get("x0_cg_lam"), _a.get("x0_cg_tv")
    if m._x0_cg:
        print(f"[load_model] {os.path.basename(path)}: x0-cg {m._x0_cg} CG iterations")
    m._fov_wide = float(_a.get("fov_wide", 0.0) or 0.0)
    if m._fov_wide:
        print(f"[load_model] {os.path.basename(path)}: trained at --fov-wide "
              f"{m._fov_wide:.0f} mm (R held)")
    m.eval()
    _wset = sorted(set(_wsteps))
    print(f"[model] {os.path.basename(path)}: n_iter={n_iter} width={w}{f' primal={wpr}' if wpr != w else ''}"
          f"{f' per-step (dual,primal) {_wsteps}' if len(_wset) > 1 else ''} "
          f"mode={ck.get('dual_mode','conv3d')} ep={ck.get('ep','?')}")
    return m
_PREFETCH = {}
_WIDE_SEEN = set()
CGLS_TUNED = {"stride": 1, "tv": 100.0, "niter": 40, "outer": 3, "lam": {"GE": 64000.0, "SI": 16000.0}}
_SR_OF = {}
_SR_CLS = []


def _ckpt_same_rays(ckpt):
    import json
    k = os.path.abspath(ckpt)
    if k not in _SR_OF:
        f = os.path.join(os.path.dirname(k), "same_rays.json")
        _SR_OF[k] = bool(json.load(open(f)).get("same_rays")) if os.path.exists(f) else False
    return _SR_OF[k]


def _same_cls():
    if not _SR_CLS:
        from hlpd._core import slab as _T
        if _T.Slab is not Slab:
            raise SystemExit("same-rays arm: train_lpd3d_c009.Slab is already replaced in this process")
        _av = sys.argv
        sys.argv = [_av[0]]
        try:
            from hlpd._core import slab_same as _TS
        finally:
            sys.argv = _av
            _T.Slab = Slab
        if _TS.SCAN_CACHE or not _TS.SAME_RAYS or _TS.SameRaysSlab.__mro__[1] is not Slab:
            raise SystemExit("same-rays arm: train_lpd3d_same was imported with other settings in this process")
        _SR_CLS.append(_TS.SameRaysSlab)
    return _SR_CLS[0]
_MODELS = {}
_LOPS = {}
_LOP_OF = {}


def _ckpt_learned_op(ckpt):
    k = os.path.abspath(ckpt)
    if k not in _LOP_OF:
        _a = torch.load(ckpt, map_location="cpu", weights_only=False).get("args") or {}
        _a = _a if isinstance(_a, dict) else vars(_a)
        _LOP_OF[k] = str(_a.get("learned_op", "") or "")
    return _LOP_OF[k]
