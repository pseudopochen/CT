"""hlpd._core.bowl_ge -- extracted from the research module `bowl_ge.py` (2026-12-16);
code verbatim, comments and docstrings removed.
Only the parts on the inference path are kept: contained.
Copyright (c) 2026 The University of Wyoming. MIT licence (see LICENSE)."""
import glob
import os
import numpy as np
import pydicom
from hlpd._core import ctpd_dict as ctpd_dict
THETA_GE = {"p2": -5.4362e-03, "tp2": +3.0870e-02, "p3": +7.8467e-04, "tp3": -4.0157e-03}
THETA_VERSION = "ge_train33_v1"
SAME_H, SAME_W, SAME_RC, SAME_DZ = 17.0, 500.0, 250.0, 1.0
SAME_VIEW_MM = 13.0


def contained(a_cov, det, pitch, offset, sid, sdd, z_lo, z_hi, rc=SAME_RC):
    nu, nv = int(det[4]), int(det[5])
    u = float(det[0]) + (np.arange(nu) + 0.5) * (float(det[1]) - float(det[0])) / nu
    v = float(det[2]) + (np.arange(nv) + 0.5) * (float(det[3]) - float(det[2])) / nv
    zs = pitch * np.asarray(a_cov, np.float64) / (2 * np.pi) + offset
    m = u / sdd
    disc = sid ** 2 - (1 + m ** 2) * (sid ** 2 - rc ** 2)
    sq = np.sqrt(np.maximum(disc, 0))
    t1, t2 = (sid - sq) / (1 + m ** 2), (sid + sq) / (1 + m ** 2)
    sl = v / sdd
    z1 = zs[:, None, None] + t1[None, :, None] * sl[None, None, :]
    z2 = zs[:, None, None] + t2[None, :, None] * sl[None, None, :]
    return ((np.minimum(z1, z2) >= z_lo) & (np.maximum(z1, z2) <= z_hi)).astype(np.float32)
