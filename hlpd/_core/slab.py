"""hlpd._core.slab -- extracted from the research module `train_lpd3d_c009.py` (2026-12-16);
code verbatim, comments and docstrings removed.
Only the parts on the inference path are kept: Slab, _F64Scale, _crop_wide, _dev_touch, _gpu_twin, _pf_io_drop, enclosed_air_mask, lung_lp_target, run_lpd, to_hu.
Copyright (c) 2026 The University of Wyoming. MIT licence (see LICENSE)."""
import os
import copy
import json
import time
import argparse
import collections
import concurrent.futures
import numpy as np
import torch
import torch.nn as nn
from odl.contrib.torch import OperatorModule
from hlpd._core.common import build_rt, jitter_subset, vol_space_from, derive_stride_acov, vpr_from_acov
from hlpd._core.model import CH
from hlpd._core.slab_crop import Window, masked_ops
from hlpd._core.lpd3d_alpd import centre_weights, ALPD3D
from hlpd._core.cgls_weights import face_weight, MARGIN
from hlpd._core.cg_init import cg_init
from hlpd._core import geomfix as _geomfix
from hlpd._core.npz_mmap import subset as _npz_subset
from hlpd._core.npz_mmap import mmap_member as _npz_mmap_member
from scipy.ndimage import gaussian_filter, label as _cc_label
_PF_STREAM = None
MU_WATER = 0.0186
BODY_HU = -500.0
POOL_N = 2
_SLAB_LRU = collections.OrderedDict()
_SLAB_LRU_MAX = 0
_SLAB_LRU_STAT = {"hit": 0, "miss": 0, "evict": 0}
_SLAB_DEV = collections.OrderedDict()
_SLAB_DEV_MAX = 0
_SLAB_DEV_STAT = {"in": 0, "out": 0, "fault": 0, "h2d_mb": 0.0}
_DEV_ATTRS = ("vol", "vol_fwd", "wmap", "wface", "mask")
_SLAB_HOST_LEAN = False
_ASTRA_GPU = False
_GPU_TWIN = {}
_BOX_OPS = False
_BOX_PART = "both"
_BOX_BP_PAD = 0
_LEARNED_OP = None
_LEARNED_KIND = "L1"
_SHADOW_ODL = [False]


def _gpu_twin(space, dev):
    dev = torch.device(dev)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    key = (tuple(np.asarray(space.min_pt, float)), tuple(np.asarray(space.max_pt, float)),
           tuple(int(v) for v in space.shape), str(dev))
    sp = _GPU_TWIN.get(key)
    if sp is None:
        import odl
        sp = odl.uniform_discr(space.min_pt, space.max_pt, space.shape, dtype="float32",
                               impl="pytorch", device=str(dev))
        _GPU_TWIN[key] = sp
    return sp


class _F64Scale:

    def __init__(self, f):
        self.f = float(f)

    def __rmul__(self, t):
        return (t.double() * self.f).to(t.dtype)


def _dev_touch(sl):
    if _SLAB_DEV_MAX <= 0:
        return
    k = id(sl)
    _SLAB_DEV.pop(k, None)
    _SLAB_DEV[k] = sl
    while len(_SLAB_DEV) > _SLAB_DEV_MAX:
        ok, osl = _SLAB_DEV.popitem(last=False)
        if ok == k:
            _SLAB_DEV[ok] = osl
            break
        osl._page_out()
        _SLAB_DEV_STAT["out"] += 1
_PF_IO = None
_PF_IO_BUF = {}
_PF_IO_STAT = {"hit": 0, "miss": 0, "drop": 0, "wait": 0.0}


def _pf_io_drop():
    if not _PF_IO_BUF:
        return
    for fut, _J in _PF_IO_BUF.values():
        fut.cancel()
        _PF_IO_STAT["drop"] += 1
    _PF_IO_BUF.clear()
AMP_DTYPE = torch.bfloat16
RUN = "/path/to/ct/lpd_runs/lpd3d_c009_v1"
_ZONE_MASKS_N = {}


def enclosed_air_mask(gt, cmask, body_hu=-500.0):
    thr = 1.0 + body_hu / 1000.0
    cm = cmask.detach().cpu().numpy()[0, 0] > 0.5
    air = cm & (gt.detach().cpu().numpy()[0, 0] <= thr)
    if air.sum() < 50:
        return torch.zeros_like(cmask)
    lab, _ = _cc_label(air)
    er = cm.copy()
    for _ in range(2):
        er[1:-1, 1:-1] &= (er[:-2, 1:-1] & er[2:, 1:-1] & er[1:-1, :-2] & er[1:-1, 2:])
    edge_ids = set(np.unique(lab[cm & ~er & air])) - {0}
    enc = air & ~np.isin(lab, list(edge_ids)) if edge_ids else air
    out = torch.zeros_like(cmask)
    out[0, 0] = torch.from_numpy(enc.astype(np.float32)).to(cmask.device, cmask.dtype)
    return out


def lung_lp_target(vol_mu, mu_water, ps, recon_d, sigma_mm, rim=10.0,
                   body_hu=-500.0, feather_mm=1.0):
    if not sigma_mm or sigma_mm <= 0:
        return vol_mu
    v = np.array(vol_mu, dtype=np.float32, copy=True)
    n, _, nz = v.shape
    c = (n - 1) / 2.0
    yy, xx = np.mgrid[0:n, 0:n]
    circ = (np.hypot(xx - c, yy - c) * ps <= recon_d / 2 - rim)
    cmt = torch.from_numpy(circ.astype(np.float32))[None, None]
    for k in range(nz):
        gn = v[:, :, k] / mu_water
        m = enclosed_air_mask(torch.from_numpy(gn.astype(np.float32))[None, None],
                              cmt, body_hu).numpy()[0, 0]
        if m.sum() < 200:
            continue
        w = gaussian_filter(m.astype(np.float32), feather_mm / ps)
        w = np.clip(w, 0.0, 1.0) * (m > 0.5)
        mf = m.astype(np.float32)
        num = gaussian_filter(v[:, :, k] * mf, sigma_mm / ps)
        den = gaussian_filter(mf, sigma_mm / ps)
        sm = np.where(den > 1e-3, num / np.maximum(den, 1e-3), v[:, :, k])
        v[:, :, k] = v[:, :, k] * (1.0 - w) + sm * w
    return v


def to_hu(mu, mu_water=None):
    mw = MU_WATER if mu_water is None else float(mu_water)
    return 1000.0 * (mu - mw) / mw


class Slab:
    def __init__(self, path, opn, dev, seed, periph_w=1.0, z_taper=0.0,
                 use_mask=False, real=False, strides=None, crop=False,
                 surround_w=1.0, mu_water=MU_WATER, dc="off", crop_cache=False,
                 pin_cache=False, target_lp_lung=0.0, free_full_proj=False,
                 mmap_proj=False, verify_mmap=False, volfwd_alias=True,
                 fov_wide=0.0, geomfix=None):
        self.path = path if not isinstance(path, dict) else path.get("_name", "<in-memory slab>")
        self.mu_water = float(mu_water)
        d = path if isinstance(path, dict) else np.load(path)
        self._gf = None
        self._mask_centres = bool(_geomfix.ENABLED if geomfix is None else geomfix)
        if self._mask_centres:
            if not isinstance(path, dict):
                self._gf = _geomfix.spec_for(path)
                d = _geomfix.View(d, self._gf)
        _v = d["vol"]
        if target_lp_lung and target_lp_lung > 0:
            _v = lung_lp_target(_v, float(mu_water or MU_WATER),
                                float(d["ps"]), float(d["recon_d"]), target_lp_lung)
        self.vol = torch.from_numpy(_v).to(dev)
        self._vol_raw = not (target_lp_lung and target_lp_lung > 0)
        _vf = d["vol_fwd"] if "vol_fwd" in d else d["vol"]
        self._vf_member = "vol_fwd.npy" if "vol_fwd" in d else "vol.npy"
        if volfwd_alias and _vf.shape == _v.shape and np.array_equal(_vf, _v):
            self.vol_fwd = self.vol
            self._alias = {"vol_fwd"}
        else:
            self.vol_fwd = torch.from_numpy(_vf).to(dev)
            self._alias = set()
        self.dsw = (torch.from_numpy(d["dsw"]).to(dev)
                    if "dsw" in d and d["dsw"].shape[0] != d["dsw"].shape[1]
                    else None)
        self.mmap_proj = bool(mmap_proj)
        self.verify_mmap = bool(verify_mmap)
        self.noise = (None if self.mmap_proj
                      else torch.from_numpy(d["noise_cov"]))
        self.a_cov = d["a_cov"].astype(np.float64)
        self.det, self.pitch, self.offset = d["det"], float(d["pitch"]), float(d["offset"])
        self.sid, self.sdd = float(d["sid"]), float(d["sdd"])
        self.ps, self.recon_d = float(d["ps"]), float(d["recon_d"])
        self.n, self.nz = int(d["space_shape"][0]), int(d["space_shape"][2])
        self.nz_t = int(self.vol.shape[2])
        self.vol_space = vol_space_from(d)
        self.mask_R = self.recon_d / 2.0
        self.pad, self.op_space = 0, self.vol_space
        if fov_wide and fov_wide > 0:
            if not real or dc != "off":
                raise SystemExit("--fov-wide needs --real and --dc off: vol_fwd has no "
                                 "content outside the reference grid")
            import odl
            _lo = np.asarray(self.vol_space.min_pt, float)
            _hi = np.asarray(self.vol_space.max_pt, float)
            _sh = np.asarray(self.vol_space.shape, int)
            _psx = (_hi[0] - _lo[0]) / _sh[0]
            self.pad = max(0, int(round((fov_wide - (_hi[0] - _lo[0])) / 2.0 / _psx)))
            if self.pad:
                _p = self.pad * _psx
                self.op_space = odl.uniform_discr(
                    [_lo[0] - _p, _lo[1] - _p, _lo[2]], [_hi[0] + _p, _hi[1] + _p, _hi[2]],
                    [int(_sh[0] + 2 * self.pad), int(_sh[1] + 2 * self.pad), int(_sh[2])],
                    dtype="float32")
        self.nw = self.n + 2 * self.pad
        self.opn, self.dev = opn, dev
        self.use_mask, self.mask_frac, self.real = use_mask, 1.0, real
        self.dc, self.dc_c = dc, {}
        self.crop, self.crop_ratio, self.wins = (crop and use_mask), 1.0, {}
        self.crop_cache = bool(crop_cache) and self.crop
        self.pin_cache = bool(pin_cache)
        if real and "fd_cov" not in d:
            raise SystemExit(f"{path}: --real needs `fd_cov` in the slab; "
                             f"rebuild with build_slab3d.py --store-real")
        self.fd = (None if (self.mmap_proj or not real)
                   else torch.from_numpy(d["fd_cov"]))
        self.z_lo, self.z_hi = float(d["space_lo"][2]), float(d["space_hi"][2])
        rng = np.random.RandomState(seed)
        if strides == "derive":
            self.stride_used = derive_stride_acov(self.a_cov)
            self.vpr = vpr_from_acov(self.a_cov)
            strides = (self.stride_used,)
        else:
            self.vpr = vpr_from_acov(self.a_cov)
            self.stride_used = (int(strides[0]) if strides else 0)
        self.pool = [jitter_subset(len(self.a_cov), rng,
                                   *( (strides,) if strides else () ))
                     for _ in range(POOL_N)]
        self.cache = {}
        self.odl_pairs = {}
        self.free_full_proj, self._freed = bool(free_full_proj), False
        self._wargs = (periph_w, z_taper, surround_w)
        _m, _w = self._mask_wmap_np()
        self.mask = torch.from_numpy(_m)[..., None].to(dev)
        self.wmap = torch.from_numpy(_w).to(dev)
        self.wface = self._wface_dev()
        self._regen = set()
        if _SLAB_HOST_LEAN:
            self._regen = {"mask", "wmap", "wface"}
            if self._vol_raw:
                self._regen.add("vol")
            if "vol_fwd" not in self._alias:
                self._regen.add("vol_fwd")
        if _SLAB_DEV_MAX > 0:
            self._page_out()

    def _mask_wmap_np(self):
        periph_w, z_taper, surround_w = self._wargs
        yy, xx = np.mgrid[0:self.n, 0:self.n]
        r_pix = self.recon_d / 2.0 / self.ps
        rr = np.sqrt((xx - (self.n - 1) / 2) ** 2 + (yy - (self.n - 1) / 2) ** 2)
        mbool = rr < r_pix - 3
        mask = mbool.astype(np.float32)
        r_mm = rr * self.ps
        ramp = 1.0 + (periph_w - 1.0) * np.clip(
            (r_mm - 80.0) / (self.recon_d / 2.0 - 80.0), 0.0, 1.0)
        w = mbool.astype(np.float32) * ramp
        w /= w[mbool].mean()
        wmap = np.repeat(w.astype(np.float32)[:, :, None], self.nz_t, axis=2)
        if z_taper > 0:
            k = np.ones(self.nz_t, dtype=np.float32)
            m = max(1, int(round(z_taper * self.nz_t)))
            ramp_z = np.linspace(0.0, 1.0, m + 2)[1:-1]
            k[:m], k[-m:] = ramp_z, ramp_z[::-1]
            k /= k.mean()
            wmap *= k[None, None, :]
        if surround_w != 1.0:
            wmap *= centre_weights(self.nz_t, surround_w)[None, None, :]
        return mask, wmap

    def _wface_dev(self):
        zc_f = np.linspace(self.z_lo + (self.z_hi - self.z_lo) / (2 * self.nz),
                           self.z_hi - (self.z_hi - self.z_lo) / (2 * self.nz),
                           self.nz)
        return torch.from_numpy(
            face_weight(zc_f, self.z_lo, self.z_hi, MARGIN)
        ).to(self.dev).view(1, 1, 1, 1, -1).expand(1, 1, self.nw, self.nw,
                                              self.nz).contiguous()

    def _page_out(self):
        d = self.__dict__
        hm = d.setdefault("_hostm", {})
        al = d.get("_alias", set())
        rg = d.get("_regen", ())
        for nm in _DEV_ATTRS:
            t = d.get(nm)
            if t is None:
                continue
            if nm in al:
                hm[nm] = None
            elif nm in rg:
                hm[nm] = None
            elif nm not in hm:
                hm[nm] = t.detach().to("cpu", copy=True)
            d.pop(nm, None)

    def page_in(self):
        d = self.__dict__
        hm = d.get("_hostm")
        if hm is None:
            return
        al = d.get("_alias", set())
        rg = d.get("_regen", ())
        _mw = None
        _t0 = time.perf_counter()
        _moved = False
        for nm in _DEV_ATTRS:
            if nm in al or nm in d:
                continue
            _moved = True
            if nm in rg:
                if nm in ("mask", "wmap") and _mw is None:
                    _mw = self._mask_wmap_np()
                d[nm] = self._regen_one(nm, _mw)
                continue
            h = hm.get(nm)
            if h is not None:
                d[nm] = h.to(self.dev)
                _SLAB_DEV_STAT["h2d_mb"] += h.element_size() * h.nelement() / 1e6
        for nm in al:
            if "vol" in d:
                d[nm] = d["vol"]
        if _moved:
            _SLAB_DEV_STAT["pin_n"] = _SLAB_DEV_STAT.get("pin_n", 0) + 1
            _SLAB_DEV_STAT["pin_s"] = (_SLAB_DEV_STAT.get("pin_s", 0.0)
                                       + time.perf_counter() - _t0)
        _SLAB_DEV_STAT["in"] += 1
        _dev_touch(self)

    def _regen_one(self, nm, mw=None):
        _SLAB_DEV_STAT["regen"] = _SLAB_DEV_STAT.get("regen", 0) + 1
        if nm in ("vol", "vol_fwd"):
            mem = "vol.npy" if nm == "vol" else self._vf_member
            a = np.array(_npz_mmap_member(self.path, mem))
            if self._gf is not None:
                a = _geomfix.vol(a, self._gf)
            _SLAB_DEV_STAT["disk_mb"] = _SLAB_DEV_STAT.get("disk_mb", 0.0) + a.nbytes / 1e6
            return torch.from_numpy(a).to(self.dev)
        if nm in ("mask", "wmap"):
            if mw is None:
                mw = self._mask_wmap_np()
            return (torch.from_numpy(mw[0])[..., None].to(self.dev) if nm == "mask"
                    else torch.from_numpy(mw[1]).to(self.dev))
        if nm == "wface":
            return self._wface_dev()
        raise KeyError(nm)

    def __getattr__(self, name):
        if name.startswith("_") or name not in _DEV_ATTRS:
            raise AttributeError(name)
        d = object.__getattribute__(self, "__dict__")
        if "_hostm" not in d:
            raise AttributeError(name)
        _SLAB_DEV_STAT["fault"] += 1
        self.page_in()
        if name in d:
            return d[name]
        raise AttributeError(name)

    def _mask_centred(self, J):
        det = self.det
        nu, nv = int(det[4]), int(det[5])
        u = float(det[0]) + (np.arange(nu) + 0.5) * (float(det[1]) - float(det[0])) / nu
        v = float(det[2]) + (np.arange(nv) + 0.5) * (float(det[3]) - float(det[2])) / nv
        zs = self.pitch * self.a_cov[J] / (2 * np.pi) + self.offset
        R = self.mask_R
        m = u / self.sdd
        disc = self.sid ** 2 - (1.0 + m ** 2) * (self.sid ** 2 - R ** 2)
        sq = np.sqrt(np.maximum(disc, 0.0))
        t1, t2 = (self.sid - sq) / (1.0 + m ** 2), (self.sid + sq) / (1.0 + m ** 2)
        slope = v / self.sdd
        z1 = zs[:, None, None] + t1[None, :, None] * slope[None, None, :]
        z2 = zs[:, None, None] + t2[None, :, None] * slope[None, None, :]
        keep = (np.minimum(z1, z2) >= self.z_lo) & (np.maximum(z1, z2) <= self.z_hi) & (disc > 0)[None, :, None]
        return torch.from_numpy(keep).to(self.dev)

    def _mask(self, J):
        det = self.det
        if self._mask_centres:
            return self._mask_centred(J)
        u = np.linspace(float(det[0]), float(det[1]), int(det[4]), dtype=np.float32)
        v = np.linspace(float(det[2]), float(det[3]), int(det[5]), dtype=np.float32)
        zs_src = (self.pitch * self.a_cov[J] / (2 * np.pi)
                  + self.offset).astype(np.float32)
        R = self.mask_R
        m = (u / self.sdd).astype(np.float64)
        disc = self.sid ** 2 - (1.0 + m ** 2) * (self.sid ** 2 - R ** 2)
        hit = disc > 0
        sq = np.sqrt(np.maximum(disc, 0.0))
        t1 = ((self.sid - sq) / (1.0 + m ** 2)).astype(np.float32)
        t2 = ((self.sid + sq) / (1.0 + m ** 2)).astype(np.float32)
        slope = (v / self.sdd).astype(np.float32)
        z1 = zs_src[:, None, None] + t1[None, :, None] * slope[None, None, :]
        z2 = zs_src[:, None, None] + t2[None, :, None] * slope[None, None, :]
        lo, hi = np.minimum(z1, z2), np.maximum(z1, z2)
        keep = (lo >= self.z_lo) & (hi <= self.z_hi) & hit[None, :, None]
        return torch.from_numpy(keep).to(self.dev)

    def _lru_touch(self, p):
        if _SLAB_LRU_MAX <= 0:
            return
        k = (id(self), p)
        _SLAB_LRU.pop(k, None)
        _SLAB_LRU[k] = (self, p)
        while len(_SLAB_LRU) > _SLAB_LRU_MAX:
            ok, (osl, opp) = _SLAB_LRU.popitem(last=False)
            if ok == k:
                _SLAB_LRU[ok] = (osl, opp)
                break
            osl.cache.pop(opp, None)
            osl.wins.pop(opp, None)
            getattr(osl, "odl_pairs", {}).pop(opp, None)
            _SLAB_LRU_STAT["evict"] += 1

    def _pf_members(self):
        return ["noise_cov.npy"] + (["fd_cov.npy"] if self.real else [])

    def prefetch_io(self, p):
        if _PF_IO is None or not self.mmap_proj:
            return
        _pf_io_drop()
        if p in self.cache:
            return
        J = self.pool[p]
        for m in self._pf_members():
            _PF_IO_BUF[(id(self), p, m)] = (
                _PF_IO.submit(_npz_subset, self.path, m, J), J)

    def _subset(self, member, J, p):
        a = self._subset_raw(member, J, p)
        return a if self._gf is None else _geomfix.rows(a, self._gf)

    def _subset_raw(self, member, J, p):
        ent = _PF_IO_BUF.pop((id(self), p, member), None) if _PF_IO is not None else None
        if ent is None:
            if _PF_IO is not None:
                _PF_IO_STAT["miss"] += 1
            return _npz_subset(self.path, member, J)
        fut, pJ = ent
        if not np.array_equal(pJ, J):
            _PF_IO_STAT["miss"] += 1
            return _npz_subset(self.path, member, J)
        t0 = time.time()
        out = fut.result()
        _PF_IO_STAT["wait"] += time.time() - t0
        _PF_IO_STAT["hit"] += 1
        return out

    def op(self, p):
        if p in self.cache:
            _SLAB_LRU_STAT["hit"] += 1
        else:
            _SLAB_LRU_STAT["miss"] += 1
        if p not in self.cache:
            if self._freed:
                raise RuntimeError(
                    f"--free-full-proj dropped the full projection arrays after all "
                    f"{len(self.pool)} pools were cached, but pool {p} is not cached. "
                    f"Either --pool changed mid-run or a caller asked for a pool the "
                    f"trainer never built; re-run without --free-full-proj.")
            J = self.pool[p]
            _sp = _gpu_twin(self.op_space, self.dev) if _ASTRA_GPU else self.op_space
            rt0 = build_rt(_sp, self.a_cov[J], self.det,
                           self.pitch, self.offset, self.sid, self.sdd)
            if _ASTRA_GPU:
                _im = rt0.get_impl()
                _im.bp_scaling_factor = _F64Scale(_im.bp_scaling_factor)
            rtn = rt0 * (1.0 / self.opn)
            F = OperatorModule(rtn).to(self.dev)
            A = OperatorModule(rtn.adjoint).to(self.dev)
            msk, win = None, None
            if self.use_mask:
                msk = self._mask(J)
                self.mask_frac = float(msk.float().mean())
                if self.crop:
                    win = Window(msk.cpu().numpy()).to(self.dev)
                    self.crop_ratio = win.ratio()
                F, A = masked_ops(F, A, msk, win)
                if _BOX_OPS and win is not None:
                    from hlpd._core.ops_box import BoxOps, autograd_pair
                    self.odl_pairs[p] = (F, A)
                    _Bx = BoxOps(rt0, self.opn, win, self.dev, bp_pad=_BOX_BP_PAD)
                    _Fb, _Ab = autograd_pair(_Bx)
                    F = _Fb if _BOX_PART in ("both", "fwd") else F
                    A = _Ab if _BOX_PART in ("both", "adj") else A
                    if _LEARNED_OP is not None and _LEARNED_KIND == "L2":
                        from learned_op_l2 import wrap
                        F, A = wrap(_Bx, _LEARNED_OP, self.det, self.dev)
                    elif _LEARNED_OP is not None:
                        from learned_op import wrap_pair
                        F, A = wrap_pair(F, A, _LEARNED_OP, win, self.det, self.dev)
            self.wins[p] = win
            if self.mmap_proj:
                if self.verify_mmap:
                    _vn = _npz_subset(self.path, "noise_cov.npy", J)
                    _full = np.load(self.path)["noise_cov"][J]
                    if not np.array_equal(_vn, _full):
                        raise RuntimeError(
                            f"--verify-mmap FAILED on {self.path}: the mapped [J] rows of "
                            f"noise_cov differ from a full np.load of the same rows. The "
                            f"store's .npy header or layout is not what npz_mmap assumes -- "
                            f"do NOT trust --mmap-proj on this store.")
                    del _full
                    print(f"[verify-mmap] OK {os.path.basename(self.path)}: mapped [J] rows "
                          f"match a full read ({_vn.nbytes / 1e6:.0f} MB checked)")
                    self.verify_mmap = False
                noiseJ = torch.from_numpy(
                    self._subset("noise_cov.npy", J, p)).to(self.dev)
                fdJ = (torch.from_numpy(
                    self._subset("fd_cov.npy", J, p)).to(self.dev)
                    if self.real else None)
            else:
                fdJ = (self.fd[J].to(self.dev) if self.fd is not None else None)
                noiseJ = self.noise[J].to(self.dev)
            if self.crop_cache and win is not None:
                _c = lambda t: (None if t is None
                                else win.crop(t[None, None])[0, 0].contiguous())
                noiseJ, fdJ, msk = _c(noiseJ), _c(fdJ), _c(msk)
            if self.pin_cache:
                _pin = lambda t: (None if t is None
                                  else t.detach().cpu().contiguous().pin_memory())
                noiseJ, fdJ = _pin(noiseJ), _pin(fdJ)
            self.cache[p] = (F, A, noiseJ, fdJ, msk)
            if (self.free_full_proj and not self._freed
                    and len(self.cache) == len(self.pool)):
                self.noise, self.fd, self._freed = None, None, True
        self._lru_touch(p)
        if _SHADOW_ODL[0] and p in getattr(self, "odl_pairs", {}):
            return tuple(self.odl_pairs[p]) + tuple(self.cache[p][2:])
        return self.cache[p]

    def prefetch(self, p):
        if not self.pin_cache:
            return
        cur = self.cache.get(p)
        if cur is None:
            return
        _, _, noiseJ, fdJ, _ = cur
        if noiseJ is None or noiseJ.is_cuda:
            return
        global _PF_STREAM
        if _PF_STREAM is None:
            _PF_STREAM = torch.cuda.Stream()
        with torch.cuda.stream(_PF_STREAM):
            n = noiseJ.to(self.dev, non_blocking=True)
            f = None if fdJ is None else fdJ.to(self.dev, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record(_PF_STREAM)
        self._pf = (p, n, f, ev)

    def _take_prefetch(self, p):
        pf = getattr(self, "_pf", None)
        if pf is None or pf[0] != p:
            return None
        _, n, f, ev = pf
        self._pf = None
        cur = torch.cuda.current_stream()
        cur.wait_event(ev)
        n.record_stream(cur)
        if f is not None:
            f.record_stream(cur)
        return n, f

    def _dev(self, t):
        if t is None or t.is_cuda:
            return t
        return t.to(self.dev, non_blocking=True)

    def to_target(self, pred):
        if self.dsw is None:
            return pred
        return torch.einsum("kj,bcxyj->bcxyk", self.dsw, pred)

    def _dc_c(self, p, fwd, win, msk):
        if p in self.dc_c:
            return self.dc_c[p]
        fdJ = self._dev(self.op(p)[3])
        with torch.no_grad():
            g0 = (fdJ / self.opn)[None, None]
            if msk is not None:
                g0 = g0 * msk
            if win is not None:
                g0 = (g0 if self.crop_cache else win.crop(g0)) * win.m_box
            mb = (win.m_box if win is not None
                  else (msk.float()[None, None] if msk is not None else None))
            Ax = fwd(self.vol_fwd[None, None])
            while Ax.dim() < g0.dim():
                Ax = Ax[None]
            if mb is None:
                c = float((Ax - g0).double().mean())
            else:
                while mb.dim() < g0.dim():
                    mb = mb[None]
                m = mb > 0
                c = float((Ax[m].double() - g0[m].double()).mean())
            del Ax, g0
        self.dc_c[p] = c
        return c

    def make_input(self, p, beta):
        fwd, adj, noiseJ, fdJ, msk = self.op(p)
        _pf = self._take_prefetch(p)
        if _pf is not None:
            noiseJ, fdJ = _pf
        else:
            noiseJ, fdJ = self._dev(noiseJ), self._dev(fdJ)
        win = self.wins.get(p)
        if self.real:
            g = ((fdJ + beta * noiseJ) / self.opn)[None, None]
            if msk is not None:
                g = g * msk
            if win is not None:
                g = (g if self.crop_cache else win.crop(g)) * win.m_box
            if self.dc != "off":
                _mb = win.m_box if win is not None else msk
                _c = self._dc_c(p, fwd, win, msk)
                g = g + (_c * _mb if _mb is not None else _c)
        else:
            nz_ = noiseJ[None, None]
            if win is not None:
                nz_ = (nz_ if self.crop_cache else win.crop(nz_)) * win.m_box
            g = fwd(self.vol_fwd[None, None]) + (beta / self.opn) * nz_
        return g, fwd, adj
_ZMW_CHECKED = [False]


def run_lpd(model, slab, g, fwd, adj):
    _k = int(getattr(model, "_x0_cg", 0) or 0)
    _x0 = None
    if _k > 0:
        with torch.no_grad():
            _x0 = cg_init(g, fwd, adj, slab.wface, float(slab.ps),
                          float((slab.z_hi - slab.z_lo) / slab.nz), float(slab.opn),
                          k=_k, lam_z=getattr(model, "_x0_cg_lam", None),
                          tv_xy=getattr(model, "_x0_cg_tv", None))
    if isinstance(model, ALPD3D):
        x0 = (_x0 if _x0 is not None else
              torch.zeros(1, 1, slab.nw, slab.nw, slab.nz, device=slab.dev))
        return _crop_wide(slab, model(g, x0, slab.wface, fwd, adj))
    f0 = (_x0.expand(1, CH, slab.nw, slab.nw, slab.nz).contiguous() if _x0 is not None
          else torch.zeros(1, CH, slab.nw, slab.nw, slab.nz, device=slab.dev))
    h0 = torch.zeros(1, CH, *g.shape[-3:], device=slab.dev)
    return _crop_wide(slab, model(g, f0, h0, fwd, adj))


def _crop_wide(slab, pred):
    p = int(getattr(slab, "pad", 0) or 0)
    if not p:
        return pred
    return pred[:, :, p:p + slab.n, p:p + slab.n, :]
