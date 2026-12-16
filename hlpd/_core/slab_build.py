"""hlpd._core.slab_build -- extracted from the research module `build_slab3d.py` (2026-12-16);
code verbatim, comments and docstrings removed.
Only the parts on the inference path are kept: find_series, geom_params, to_proj_z.
Copyright (c) 2026 The University of Wyoming. MIT licence (see LICENSE)."""
import os
import json
import glob
import argparse
import numpy as np
import pydicom
import torch
import odl
from hlpd._core import geomfix as _geomfix
from hlpd._core.common import SLAB
ROOTS = ["/path/to/ct/chest", "/path/to/ct/liver"]
ROOT = ROOTS[0]
SLAB_MM = SLAB * 1.25
TRIM_MM = 30.0
TRAIN_STEP = 6.0
VAL_HALF = 18.0


def find_series(pid):
    out = {}
    cand = [p for r in ROOTS for p in sorted(glob.glob(os.path.join(r, pid, "*", "*")))]
    for d in cand:
        f = glob.glob(os.path.join(d, "*.dcm"))
        if not f:
            continue
        sd = str(getattr(pydicom.dcmread(f[0], stop_before_pixels=True),
                         "SeriesDescription", "")).lower()
        if "full dose" in sd and "image" in sd:
            out["img"] = d
        elif "full dose" in sd and "projection" in sd:
            out["fd"] = d
        elif "low dose" in sd and "projection" in sd:
            out["ld"] = d
    missing = {"img", "fd", "ld"} - set(out)
    if missing:
        raise SystemExit(f"{pid}: missing series {sorted(missing)} (found {out})")
    return out["img"], out["fd"], out["ld"]


def geom_params(c, table, vs, angle_offset, det_offset):
    sel = table[vs]
    raw = np.unwrap(np.array([r[2] for r in sel], dtype=np.float64))
    z = ((np.array([r[3] for r in sel], dtype=np.float64)
          - c.get("z_offset", 0.0)) / c.get("z_sign", 1.0))
    a = raw + angle_offset
    order = np.argsort(a)
    a, z = a[order], z[order]
    ca, cb = np.polyfit(a, z, 1)
    pitch, offset = ca * 2 * np.pi, cb
    n_ch, n_rows = c["n_channels"], c["n_rows"]
    gamma = (np.arange(n_ch) - (c["central_channel"] - 1.0)) \
        * c["ch_spacing"] / c["sdd"]
    u_ch = c["sdd"] * np.tan(gamma)
    du = (u_ch[-1] - u_ch[0]) / (n_ch - 1)
    umin, umax = -u_ch[-1] - du / 2 + det_offset, -u_ch[0] + du / 2 + det_offset
    dv = c["row_spacing"]
    vmin = -(c["central_row"] - 0.5) * dv
    vmax = vmin + n_rows * dv
    vmin, vmax = -vmax, -vmin
    det = (umin, umax, vmin, vmax, n_ch, n_rows)
    return a, pitch, offset, order, det, u_ch


def to_proj_z(c, z):
    return c.get("z_sign", 1.0) * np.asarray(z) + c.get("z_offset", 0.0)
