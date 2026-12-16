"""hlpd._core.common -- extracted from the research module `slab3d_common.py` (2026-12-16);
code verbatim, comments and docstrings removed.
Only the parts on the inference path are kept: FLIP_U, SLAB, build_rt, derive_stride_acov, derived_path, jitter_subset, opnorm_converged, vol_space_from, vpr_from_acov.
Copyright (c) 2026 The University of Wyoming. MIT licence (see LICENSE)."""
import os
import warnings
import numpy as np
import odl
import odl.applications.tomo as odl_tomo
SLAB = 20
FLIP_U, V_FLIP = True, True
STRIDES = (4, 5, 6)
ROOT = "/path/to/ct"
DERIVED = os.path.join(ROOT, "derived")
OUT = os.path.join(DERIVED, "slab3d_c009_a0_ps")
RAW_ROOTS = tuple(os.path.join(ROOT, d) for d in ("chest", "liver", "brain"))


def derived_path(name):
    name = str(name)
    if not os.path.isabs(name):
        return os.path.join(DERIVED, name)
    real = os.path.realpath(name)
    for r in RAW_ROOTS:
        if real == os.path.realpath(r) or real.startswith(os.path.realpath(r) + os.sep):
            raise SystemExit(
                f"[REFUSED] {name} is inside the RAW Mayo download ({r}). That "
                f"tree is read-only and is the source of every derived dataset; "
                f"nothing may be written into it. Use a name under {DERIVED}.")
    if not real.startswith(os.path.realpath(DERIVED) + os.sep):
        warnings.warn(f"output {name} is outside the derived root {DERIVED}; "
                      f"pass a bare name to land there automatically", stacklevel=2)
    return name


def vol_space_from(store):
    lo = store["space_lo"]; hi = store["space_hi"]; shp = store["space_shape"]
    return odl.uniform_discr(lo, hi, [int(x) for x in shp], dtype="float32")


def build_rt(vol_space, a_sub, det, pitch, offset, sid, sdd):
    apart = odl.nonuniform_partition(np.asarray(a_sub, dtype=np.float64))
    dpart = odl.uniform_partition([det[0], det[2]], [det[1], det[3]],
                                  [int(det[4]), int(det[5])])
    geom = odl_tomo.ConeBeamGeometry(apart, dpart, src_radius=float(sid),
                                     det_radius=float(sdd - sid),
                                     pitch=float(pitch),
                                     offset_along_axis=float(offset))
    return odl_tomo.RayTransform(vol_space, geom, impl="astra_cuda")
OPN_METHOD = "power_method ones-start maxiter200 rtol1e-7"


def opnorm_converged(rt):
    return float(odl.power_method_opnorm(rt, xstart=rt.domain.one(), maxiter=200, rtol=1e-7, atol=0.0))


def vpr_from_acov(a_cov):
    a = np.unwrap(np.asarray(a_cov, dtype=np.float64))
    span = abs(a[-1] - a[0]) / (2.0 * np.pi)
    return float(len(a)) / max(span, 1e-9)


def derive_stride_acov(a_cov, target=500.0, floor=430.0):
    v = vpr_from_acov(a_cov)
    s = max(1, int(round(v / float(target))))
    while s > 1 and v / s < floor:
        s -= 1
    return s


def jitter_subset(n_cov, rng, strides=STRIDES):
    s = int(rng.choice(strides))
    starts = np.arange(0, n_cov - s, s)
    idx = starts + rng.randint(0, s, size=starts.shape)
    return np.clip(idx, 0, n_cov - 1)
