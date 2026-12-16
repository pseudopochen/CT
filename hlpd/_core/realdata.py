"""hlpd._core.realdata -- extracted from the research module `probe_3d_slab.py` (2026-12-16);
code verbatim, comments and docstrings removed.
Only the parts on the inference path are kept: MU_WATER, prep_real.
Copyright (c) 2026 The University of Wyoming. MIT licence (see LICENSE)."""
import os
from multiprocessing import Pool
import numpy as np
import pydicom
import torch
import odl
import odl.applications.tomo as odl_tomo
from odl.contrib.torch import OperatorModule
from hlpd._core.ctpd_rebin import load_view
ROOT = "/path/to/ct/chest"
CACHE = os.path.expanduser("~/.ctpd_cache")
IMG = f"{ROOT}/C009/40176/52856"
FD = f"{ROOT}/C009/53930/02612"
MU_WATER = 0.0186
NZ = 32
ANGLE_OFFSET, DET_OFFSET = -0.012770701843860947, 0.0


def prep_real(sel, order, u_ch, flip_u, v_flip, cyl=None):
    with Pool(8) as pool:
        views = pool.map(load_view, [r[0] for r in sel], chunksize=8)
    real = np.stack(views)
    u_flat = np.linspace(u_ch[0], u_ch[-1], len(u_ch))
    real = np.stack([
        np.stack([np.interp(u_flat, u_ch, view[:, r])
                  for r in range(view.shape[1])], axis=-1)
        for view in real]).astype(np.float32)
    if cyl is not None:
        from hlpd._core import geomfix as _gfx
        sdd, rs, cr, dof = cyl
        nv = real.shape[2]
        u_mod = (u_flat - dof) if flip_u else (u_flat + dof)
        i0, w = _gfx.cyl_weights(u_mod, -(cr - 0.5) * rs, rs, nv, sdd)
        real = _gfx.cyl_remap(real, i0, w)
    real = real[order]
    if flip_u:
        real = real[:, ::-1, :]
    if v_flip:
        real = real[:, :, ::-1]
    return np.ascontiguousarray(real)
