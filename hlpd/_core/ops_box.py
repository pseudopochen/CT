"""hlpd._core.ops_box -- extracted from the research module `astra_box.py` (2026-12-16);
code verbatim, comments and docstrings removed.
Only the parts on the inference path are kept: BoxOps, _delete_projectors, _odl_impl, box_ops.
Copyright (c) 2026 The University of Wyoming. MIT licence (see LICENSE)."""
import weakref
import astra
import numpy as np
import torch
_GPU_SET = set()


def _delete_projectors(ids):
    for i in ids:
        try:
            astra.projector3d.delete(i)
        except Exception:
            pass


def _odl_impl(rt):
    im = rt.get_impl()
    if getattr(im, "projector_id", None) is None:
        im.create_ids()
    return im


class BoxOps:

    def __init__(self, rt, opn, win, dev, bp_pad=0):
        im = _odl_impl(rt)
        pg, vg = im.proj_geom, im.vol_geom
        if pg["type"] != "cone_vec":
            raise ValueError(f"expected an ASTRA cone_vec geometry from ODL, got {pg['type']}")
        vec = np.asarray(pg["Vectors"], dtype=np.float64)
        R, C = int(pg["DetectorRowCount"]), int(pg["DetectorColCount"])
        if (len(vec), R, C) != (win.nview, win.nu, win.nv):
            raise ValueError(f"ASTRA (angles, rows, cols) {(len(vec), R, C)} != Window "
                             f"{(win.nview, win.nu, win.nv)}")
        Rn, Cn = win.u_hi - win.u_lo, win.W
        v = vec[win.v0:win.v1].copy()
        sh_c = win.first.astype(np.float64) + Cn / 2.0 - C / 2.0
        sh_r = win.u_lo + Rn / 2.0 - R / 2.0
        v[:, 3:6] += sh_c[:, None] * v[:, 6:9] + sh_r * v[:, 9:12]
        self.proj_geom = astra.create_proj_geom("cone_vec", Rn, Cn, v)
        self.vol_geom = vg
        self.pid = astra.create_projector("cuda3d", self.proj_geom, vg)
        self.bp_pad = q = int(bp_pad)
        self.pid_bp = self.pid
        if q:
            vb = vec[win.v0:win.v1].copy()
            vb[:, 3:6] += sh_c[:, None] * vb[:, 6:9] + sh_r * vb[:, 9:12]
            self.pid_bp = astra.create_projector(
                "cuda3d", astra.create_proj_geom("cone_vec", Rn + 2 * q, Cn + 2 * q, vb), vg)
        self.vshape = tuple(astra.geom_size(vg))
        self.pshape = tuple(astra.geom_size(self.proj_geom))
        self.fs = float(im.fp_scaling_factor)
        self.bs = float(im.bp_scaling_factor)
        self.c = 1.0 / float(opn)
        try:
            dw = rt.domain.weighting.const
        except AttributeError:
            dw = 1.0
        try:
            rw = rt.range.weighting.const
        except AttributeError:
            rw = 1.0
        self.kappa = dw / rw
        self.mb = win.m_box.to(dev)
        self.dev = torch.device(dev)
        idx = self.dev.index if self.dev.index is not None else torch.cuda.current_device()
        if idx not in _GPU_SET:
            astra.set_gpu_index(idx)
            _GPU_SET.add(idx)
        self._fin = weakref.finalize(self, _delete_projectors,
                                     sorted({self.pid, self.pid_bp}))

    def _fp1(self, x):
        out = torch.zeros(self.pshape, dtype=torch.float32, device=self.dev)
        astra.experimental.direct_FP3D(self.pid, x.contiguous(), out)
        if self.fs != 1.0:
            out = out * self.fs
        return out.transpose(0, 1)

    def _bp1(self, y):
        out = torch.zeros(self.vshape, dtype=torch.float32, device=self.dev)
        yt = y.transpose(0, 1)
        if self.bp_pad:
            q = self.bp_pad
            yt = torch.nn.functional.pad(yt, (q, q, 0, 0, q, q))
        astra.experimental.direct_BP3D(self.pid_bp, out, yt.contiguous())
        return (out.double() * self.bs).float()

    def fwd(self, f):
        b, c = f.shape[:2]
        y = torch.stack([torch.stack([self._fp1((f[i, j] * self.c).float()) for j in range(c)])
                         for i in range(b)])
        return y * self.mb

    def adj(self, h):
        b, c = h.shape[:2]
        hm = (h * self.mb).float()
        return torch.stack([torch.stack([self._bp1(hm[i, j]) * self.c for j in range(c)])
                            for i in range(b)])

    def close(self):
        self._fin()


def box_ops(slab, p=0, bp_pad=0):
    from hlpd._core.common import build_rt
    slab.op(p)
    win = slab.wins.get(p)
    if win is None:
        raise ValueError("box_ops needs a Slab built with crop=True and use_mask=True")
    J = slab.pool[p]
    rt = build_rt(slab.op_space, slab.a_cov[J], slab.det, slab.pitch, slab.offset, slab.sid, slab.sdd)
    return BoxOps(rt, slab.opn, win, slab.dev, bp_pad=bp_pad)
