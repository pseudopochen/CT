"""hlpd._core.slab_same -- extracted from the research module `train_lpd3d_same.py` (2026-12-16);
code verbatim, comments and docstrings removed.
Only the parts on the inference path are kept: SameRaysSlab, _pop.
Copyright (c) 2026 The University of Wyoming. MIT licence (see LICENSE)."""
import json, os, sys
import numpy as np
import torch


def _pop(argv, name, default, typ):
    if name in argv:
        i = argv.index(name); v = typ(argv[i + 1]); del argv[i:i + 2]; return v
    return default
SAME_RAYS = bool(_pop(sys.argv, "--same-rays", 1, int))
SCAN_CACHE = bool(_pop(sys.argv, "--scan-cache", 0, int))
Z_FREE = bool(_pop(sys.argv, "--z-free", 0, int))
TARGET = _pop(sys.argv, "--target", "ref", str)
HYB_SUPPORT = _pop(sys.argv, "--hyb-support", "ref-circle", str)
Z_DRAW = _pop(sys.argv, "--z-draw", "uniform", str)
Z_PROFILE = _pop(sys.argv, "--z-profile", "trunk", str)
EXT_W = _pop(sys.argv, "--ext-w", 1.0, float)
EXT_TAPER = _pop(sys.argv, "--ext-taper-mm", 5.0, float)
EXT_CORR = bool(_pop(sys.argv, "--ext-corr", 1, int))
HYB_SEAM = _pop(sys.argv, "--hyb-seam", "off", str)
HYB_SEAM_MM = _pop(sys.argv, "--hyb-seam-mm", 10.0, float)
HYB_SEAM_PX = _pop(sys.argv, "--hyb-seam-px", "all", str)
HYB_CORNERS = bool(_pop(sys.argv, "--hyb-corners", 1, int))
if Z_DRAW != "uniform" and not Z_FREE:
    raise SystemExit("[ABORT] --z-draw needs --z-free 1")
if HYB_SEAM != "off" and TARGET != "hybrid":
    raise SystemExit("[ABORT] --hyb-seam needs --target hybrid")
if Z_PROFILE != "trunk" and not SCAN_CACHE:
    raise SystemExit("[ABORT] --z-profile b5 needs --scan-cache 1 (35-plane targets)")
if TARGET not in ("ref", "hybrid"):
    raise SystemExit(f"[ABORT] --target {TARGET}: ref or hybrid")
if (Z_FREE or TARGET != "ref") and not SCAN_CACHE:
    raise SystemExit("[ABORT] --z-free / --target hybrid need --scan-cache 1 (they cut slabs from the scan cache)")
import odl
from hlpd._core import bowl_ge as B
from hlpd._core import slab as T
_Base = T.Slab
if SCAN_CACHE:
    if not SAME_RAYS:
        raise SystemExit("[ABORT] --scan-cache 1 needs --same-rays 1")
    import scan_cache as SC
    SC.CacheSlab.TARGET_HALF = float(B.SAME_H)
    _Base = SC.CacheSlab


class SameRaysSlab(_Base):
    def __init__(self, *args, **kw):
        self.__dict__["_sr_defer"] = True
        super().__init__(*args, **kw)
        self.__dict__["_sr_defer"] = False
        if not self.real:
            raise SystemExit("[ABORT] SameRaysSlab needs real=True")
        if self.dsw is not None or self.nz != self.nz_t:
            raise SystemExit(f"[ABORT] {self.path}: forward grid != target grid (dsw / nz {self.nz} vs nz_t {self.nz_t}); same-rays "
                             f"is defined for 1 mm chest stores only")
        dz, K = float(B.SAME_DZ), int(round(B.SAME_H / B.SAME_DZ))
        t_lo, t_hi, nz_t = float(self.z_lo), float(self.z_hi), int(self.nz_t)
        if abs((t_hi - t_lo) / nz_t - dz) > 1e-6 or nz_t % 2 != 1 or nz_t > 2 * K + 1:
            raise SystemExit(f"[ABORT] {self.path}: target planes {nz_t} x {(t_hi - t_lo) / nz_t:.4f} mm, need odd count at {dz} mm <= {2 * K + 1}")
        zc = 0.5 * (t_lo + t_hi)
        nz = 2 * K + 1
        z_lo, z_hi = zc - (K + 0.5) * dz, zc + (K + 0.5) * dz
        if abs(float(self.op_space.max_pt[0] - self.op_space.min_pt[0]) - (self.n + 2 * self.pad) * self.ps) > 1e-3 or self.pad < 0:
            raise SystemExit("[ABORT] same-rays needs --fov-wide 500 (CGLS's grid width)")
        if abs(float(B.SAME_W) - float(self.op_space.max_pt[0] - self.op_space.min_pt[0])) > 2 * self.ps:
            raise SystemExit(f"[ABORT] op grid width {float(self.op_space.max_pt[0] - self.op_space.min_pt[0]):.2f} mm != SAME_W {B.SAME_W}")
        lo, hi = np.asarray(self.op_space.min_pt, float), np.asarray(self.op_space.max_pt, float)
        self.op_space = odl.uniform_discr([lo[0], lo[1], z_lo], [hi[0], hi[1], z_hi], [self.nw, self.nw, nz], dtype="float32")
        self.sr_target = (t_lo, t_hi)
        self.z_lo, self.z_hi, self.nz = z_lo, z_hi, nz
        k0 = K - nz_t // 2
        zf = z_lo + (np.arange(nz) + 0.5) * dz
        zt = t_lo + (np.arange(nz_t) + 0.5) * dz
        assert np.allclose(zf[k0:k0 + nz_t], zt, atol=1e-6), (zf[k0:k0 + nz_t], zt)
        sel = np.zeros((nz_t, nz), np.float32)
        sel[np.arange(nz_t), k0 + np.arange(nz_t)] = 1.0
        self.dsw = torch.from_numpy(sel).to(self.dev)
        self.wface = self._wface_dev()
        if T._SLAB_DEV_MAX > 0:
            self._page_out()

    def _page_out(self):
        if self.__dict__.get("_sr_defer", False):
            return
        return super()._page_out()

    def _mask(self, J):
        m = B.contained(self.a_cov[J], self.det, self.pitch, self.offset, self.sid, self.sdd, self.z_lo, self.z_hi)
        return torch.from_numpy(m > 0).to(self.dev)

    _mask_centred = _mask
if SAME_RAYS:
    T.Slab = SameRaysSlab
FREE_LAYER = Z_FREE or TARGET != "ref" or Z_PROFILE != "trunk"
if FREE_LAYER:
    import scan_cache_free as F

    def _argval(name, default):
        return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default
    F.CFG.update(z_free=Z_FREE, target=TARGET, support=HYB_SUPPORT, seed=int(_argval("--seed", 0)),
                 slab_edge=float(_argval("--slab-edge", 0.0)), half=float(SC.CacheSlab.TARGET_HALF),
                 data_dirs=frozenset(os.path.abspath(x) for x in _argval("--data", "").split(",") if x),
                 z_draw=Z_DRAW, z_profile=Z_PROFILE, ext_w=EXT_W, ext_taper_mm=EXT_TAPER, ext_corr=EXT_CORR,
                 seam=HYB_SEAM, seam_mm=HYB_SEAM_MM, seam_px=HYB_SEAM_PX, corners=HYB_CORNERS,
                 run=_argval("--run", None), surround_w=float(_argval("--surround-w", 0.2)))
    T.Slab = F.make(SameRaysSlab)
