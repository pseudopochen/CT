"""hlpd._core.cgls_weights -- extracted from the research module `predict_cgls.py` (2026-12-16);
code verbatim, comments and docstrings removed.
Only the parts on the inference path are kept: LAM_Z, MARGIN, TV_XY, face_weight.
Copyright (c) 2026 The University of Wyoming. MIT licence (see LICENSE)."""
import os
import glob
import json
import time
import zlib
import argparse
import numpy as np
import odl
import odl.applications.tomo as odl_tomo
import pydicom
from scipy.ndimage import gaussian_filter1d
from hlpd._core import geomfix as _geomfix
MANIFEST = "/path/to/ct/derived/build_manifest.json"
NZ_TARGET  = 12
DZ_MAX     = 1.0
D_FLOOR_NZ = 11.0
LAM_Z      = 4000.0
MARGIN     = 5.0
NITER      = 20
TV_XY      = 250.0
TV_OUTER   = 3
TV_EPS     = 0.5
FOV_WIDE   = 500.0
TARGET_VPR = 500
IMG_SIZE   = 512


def face_weight(zc, z_lo, z_hi, margin, floor=0.02):
    d = np.minimum(zc - z_lo, z_hi - zc)
    w = np.clip(1.0 - d / max(margin, 1e-6), 0.0, 1.0)
    return np.maximum(w, floor).astype(np.float32)
_GF = {"v_flip": True, "flip_x": False, "ang": 0.0, "dof": 0.0, "enabled": False, "cyl_par": None}
