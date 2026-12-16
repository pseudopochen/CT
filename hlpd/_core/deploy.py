"""hlpd._core.deploy -- extracted from the research module `deploy3d.py` (2026-12-16);
code verbatim, comments and docstrings removed.
Only the parts on the inference path are kept: D, GE_ZRESCALE, SI_ZRESCALE, SLAB_MM, Scan, ZFIX_SI_REQUESTED, _GF, _LPD_SR, img_header_index, opn_of, setup_lpd, slab_meta, solve_lpd.
Copyright (c) 2026 The University of Wyoming. MIT licence (see LICENSE)."""
import argparse
import json
import os
import socket
import sys
import threading
import time
import numpy as np
import odl
import pydicom
import torch
from hlpd._core import slab_build as BS
from hlpd._core.ctpd_rebin import index_series, calibrate_z_mapping, decimate_ffs
from hlpd._core.realdata import prep_real, MU_WATER
from hlpd._core.common import FLIP_U, build_rt, opnorm_converged, derived_path
from hlpd._core import geomfix as _geomfix
from hlpd._core.ops_box import box_ops
from hlpd._core.slab import Slab, run_lpd, to_hu
from hlpd._core import panel as P
D = "/path/to/ct/derived"
SLAB_MM = 13.0


def img_header_index(img_dir):
    rows = []
    for f in os.listdir(img_dir):
        if not f.endswith(".dcm"):
            continue
        d = pydicom.dcmread(os.path.join(img_dir, f), stop_before_pixels=True)
        ipp = [float(x) for x in d.ImagePositionPatient]
        rows.append((ipp[2], ipp, float(d.PixelSpacing[0]), int(d.Rows), float(d.ReconstructionDiameter),
                     float(getattr(d, "TableHeight", 0.0) or 0.0), float(getattr(d, "SliceThickness", 0) or 0)))
    rows.sort(key=lambda r: r[0])
    return rows


def slab_meta(rows, z_lo, z_hi):
    win = [r for r in rows if z_lo - 1e-6 <= r[0] <= z_hi + 1e-6]
    if not win:
        return np.zeros(0), None
    zs = np.array([r[0] for r in win])
    _, ipp0, ps_, n_, rd, th, _ = win[0]
    ipp = list(ipp0)
    cy = ipp[1] + (n_ - 1) / 2 * ps_
    if th and abs(cy + th) < abs(cy):
        ipp[1] += th
    return zs, (ipp, ps_, n_, rd)
_GF = {"flip_x": False}
SI_ZRESCALE = "auto"
ZFIX_SI_REQUESTED = False
GE_ZRESCALE = "auto"


class Scan:

    def __init__(self, patient, dose, offsets, tlog):
        t = time.perf_counter()
        IMG, FD, LD = BS.find_series(patient) if isinstance(patient, str) else patient
        _pid = patient if isinstance(patient, str) else "scan"
        self.ser = LD if dose == "ld" else FD
        cache = os.path.join(D, f"deploy3d_index_{os.environ.get('SLURM_JOB_ID', os.getpid())}")
        os.makedirs(cache, exist_ok=True)
        c, table = index_series(self.ser, os.path.join(cache, f"{_pid}_{dose}.json"), allow_ffs=True)
        calibrate_z_mapping(c, table, IMG)
        if str(c.get("ffs", "FFSNONE")) != "FFSNONE":
            c, table = decimate_ffs(c, table)
        self.zr = None
        _mode = GE_ZRESCALE
        if _mode == "auto" and offsets.startswith("manifest:"):
            _man = json.load(open(os.path.join(derived_path(offsets.split(":", 1)[1]), "manifest.json")))
            _mode = "on" if (_man.get("z_rescale") or {}).get("mode") == "nominal" else "off"
        if _mode in ("on", "auto"):
            import ge_zrescale as _GZ
            c, table, self.zr = _GZ.apply(c, table, IMG)
        _smode = SI_ZRESCALE
        if _smode == "auto" and (offsets.startswith("manifest:") or ZFIX_SI_REQUESTED):
            _smode = "off"
        if _smode in ("on", "auto") and self.zr is None:
            import ge_zrescale as _GZ
            c, table, self.zr = _GZ.apply_si(c, table, IMG)
            if self.zr and self.zr.get("mode") == "si-first":
                _ge, _h = _GZ.is_ge(IMG)
                _feed = abs(float(_h[0x0018, 0x9310].value)) if (0x0018, 0x9310) in _h else None
                _tags = [t for t in ("SpiralPitchFactor", "SingleCollimationWidth") if t in _h]
                if (_feed is not None and abs(_feed - 34.49) > 1e-6) or _tags:
                    print(f"[si-zrescale] WARNING {patient}: header unlike the validated scans (feed {_feed}, tags {_tags}): the Siemens z-rescale was "
                          f"validated only on feed-34.49 headers without these tags; C030, the one such scan, was already aligned and the rescale moved "
                          f"it +0.47 mm. Consider --si-z-rescale off for this scan and check its z alignment.", flush=True)
        tlog("index + z map + FFS" + (" + z-rescale" if self.zr and self.zr.get("mode") != "si-skipped-hfs" else ""), t)
        t = time.perf_counter()
        if offsets.startswith("manifest:"):
            man = json.load(open(os.path.join(derived_path(offsets.split(":", 1)[1]), "manifest.json")))
            self.ang, self.dof = float(man["angle_offset"]), float(man["det_offset"])
        else:
            self.ang, self.dof = 0.0, 0.0
        global _GF
        _GF = _geomfix.raw(c, self.ser, self.ang, self.dof)
        self.ang, self.dof = _GF["ang"], _GF["dof"]
        self.c, self.table = c, table
        self.mu = float(c.get("mu_water", MU_WATER))
        self.zs_all = np.array([r[3] for r in table])
        self.rows = img_header_index(IMG)
        tlog("image headers", t)
        t = time.perf_counter()
        _, _, _, _, _, u_ch = BS.geom_params(c, table, slice(0, 200), self.ang, self.dof)
        self.full = prep_real(table, np.arange(len(table)), u_ch, FLIP_U, _GF["v_flip"], cyl=_GF["cyl_par"])
        tlog(f"series into memory {self.full.shape} ({self.full.nbytes / 1e9:.1f} GB)", t)
        row_iso = c["row_spacing"] * c["sid"] / c["sdd"]
        self.need = SLAB_MM / 2 + c["n_rows"] * row_iso / 2 + 2.0
        img_zs = np.array([r[0] for r in self.rows])
        thick = self.rows[0][6] or float(np.diff(img_zs).mean())
        self.thickness = thick
        zsi = np.sort((np.array([self.zs_all.min(), self.zs_all.max()], dtype=np.float64)
                       - c.get("z_offset", 0.0)) / c.get("z_sign", 1.0))
        zc_lo = max(img_zs.min() + SLAB_MM / 2, zsi[0] + self.need) + BS.TRIM_MM
        zc_hi = min(img_zs.max() - SLAB_MM / 2, zsi[1] - self.need) - BS.TRIM_MM
        self.centers = img_zs[(img_zs >= zc_lo) & (img_zs <= zc_hi)]

    def slab_dict(self, zc):
        zs, meta = slab_meta(self.rows, zc - SLAB_MM / 2, zc + SLAB_MM / 2)
        if meta is None:
            return None
        ipp, ps, n, recon_d = meta
        nz = len(zs)
        dz = float(np.diff(zs).mean()) if nz > 1 else SLAB_MM
        if nz < 3 or (zs[-1] - zs[0]) < SLAB_MM - 2.0 * dz:
            return None
        i0 = int(np.argmin(np.abs(zs - zc)))
        if abs(zs[i0] - zc) > 0.01:
            return None
        k = min(i0, nz - 1 - i0, int(np.floor(SLAB_MM / 2 / dz)))
        if k < 1:
            return None
        zs, nz = zs[i0 - k:i0 + k + 1], 2 * k + 1
        space_lo = [ipp[0] - ps / 2, ipp[1] - ps / 2, zs[0] - dz / 2]
        space_hi = [ipp[0] - ps / 2 + n * ps, ipp[1] - ps / 2 + n * ps, zs[-1] + dz / 2]
        zcp = float(BS.to_proj_z(self.c, zc))
        idx = np.where((self.zs_all >= zcp - self.need) & (self.zs_all <= zcp + self.need))[0]
        vs = slice(int(idx.min()), int(idx.max()) + 1)
        aa, pitch, offset, order, det, _ = BS.geom_params(self.c, self.table, vs, self.ang, self.dof)
        sino = (self.full[vs] if np.array_equal(order, np.arange(len(order)))
                else self.full[vs][order])
        vol = np.zeros((n, n, nz), dtype=np.float32)
        return {"_name": f"<deploy zc={zc:.2f}>", "vol": vol, "vol_fwd": vol, "a_cov": aa.astype(np.float32),
                "noise_cov": sino, "fd_cov": sino, "pitch": pitch, "offset": offset,
                "det": np.array(det, dtype=np.float64), "sid": self.c["sid"], "sdd": self.c["sdd"],
                "space_lo": np.array(space_lo), "space_hi": np.array(space_hi), "space_shape": np.array([n, n, nz]),
                "ps": ps, "recon_d": recon_d, "zc": zc, "dsw": np.eye(nz, dtype=np.float32),
                "target_z": zs.astype(np.float32), "fwd_z": zs.astype(np.float32), "thickness": np.float32(self.thickness)}


def opn_of(d):
    vol_space = odl.uniform_discr(list(d["space_lo"]), list(d["space_hi"]), [int(x) for x in d["space_shape"]],
                                  dtype="float32")
    aa = np.asarray(d["a_cov"], dtype=np.float64)
    rt_s = build_rt(vol_space, aa[::4], tuple(d["det"]), float(d["pitch"]), float(d["offset"]), float(d["sid"]), float(d["sdd"]))
    return float(opnorm_converged(rt_s))
_LPD_SR = [False]


def setup_lpd(src, k, opn, mu, dev, fov, beta):
    if _LPD_SR[0]:
        from hlpd._core import bowl_ge as _B
        s = P._same_cls()(src, opn, dev, seed=1000 + k, real=True, use_mask=True, strides=(2,), crop=True, mu_water=mu, fov_wide=float(_B.SAME_W))
        g, _, _ = s.make_input(0, beta)
        return s, g, box_ops(s, 0)
    s = Slab(src, opn, dev, seed=1000 + k, real=True, use_mask=True, strides=(2,), crop=True, mu_water=mu,
             **({"fov_wide": fov} if fov else {}))
    g, _, _ = s.make_input(0, beta)
    return s, g, box_ops(s, 0)


def solve_lpd(net, st, amp):
    s, g, B = st
    with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp == "bf16"):
        pr = to_hu(s.to_target(run_lpd(net, s, g, B.fwd, B.adj))[0, 0].float(), s.mu_water)
    out = pr[:, :, s.nz_t // 2].cpu().numpy().astype(np.float32)
    B.close()
    return _geomfix.flip_x(out, _GF)
