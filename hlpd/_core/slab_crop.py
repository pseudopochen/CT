"""hlpd._core.slab_crop -- extracted from the research module `slab_crop.py` (2026-12-16);
code verbatim, comments and docstrings removed.
Only the parts on the inference path are kept: Window, masked_ops.
Copyright (c) 2026 The University of Wyoming. MIT licence (see LICENSE)."""
import numpy as np
import torch
import torch.nn.functional as Fnn


class Window:

    def __init__(self, keep):
        keep = np.asarray(keep)
        nview, nu, nv = keep.shape
        anyv = keep.any(1)
        self.have = anyv.any(1)
        vi = np.where(self.have)[0]
        if vi.size == 0:
            raise ValueError("no contained rays at all -- geometry is wrong")
        if vi.size != vi[-1] - vi[0] + 1:
            raise ValueError("non-empty views are not contiguous -- geometry drift")
        self.v0, self.v1 = int(vi[0]), int(vi[-1]) + 1
        kp = keep[self.v0:self.v1]

        ui = np.where(kp.any(2).any(0))[0]
        self.u_lo, self.u_hi = int(ui[0]), int(ui[-1]) + 1

        av = anyv[self.v0:self.v1]
        first = av.argmax(1)
        last = av.shape[1] - 1 - av[:, ::-1].argmax(1)
        self.W = int((last - first + 1).max())
        self.first = np.clip(first, 0, nv - self.W).astype(np.int64)
        self.nv, self.nu, self.nview = int(nv), int(nu), int(nview)
        self.nvw = self.v1 - self.v0
        self.u_pad = self.nu - self.u_hi
        self.v_pad = self.nview - self.v1

        idx = self.first[:, None] + np.arange(self.W)
        self._idx = torch.from_numpy(idx)[None, None, :, None, :]
        self._groups = [(int(o), torch.from_numpy(np.where(self.first == o)[0]))
                        for o in np.unique(self.first)]
        self.m_box = torch.from_numpy(
            np.take_along_axis(kp[:, self.u_lo:self.u_hi, :],
                               idx[:, None, :], axis=2).astype(np.float32)
        )[None, None]

    def to(self, dev):
        self._idx = self._idx.to(dev)
        self.m_box = self.m_box.to(dev)
        self._groups = [(o, v.to(dev)) for o, v in self._groups]
        return self

    def crop(self, y):
        return torch.take_along_dim(
            y[:, :, self.v0:self.v1, self.u_lo:self.u_hi, :], self._idx, dim=-1)

    def scatter(self, yc):
        b, c = yc.shape[:2]
        z = yc.new_zeros((b, c, self.nvw, self.u_hi - self.u_lo, self.nv))
        for o, vsel in self._groups:
            z[:, :, vsel, :, o:o + self.W] = yc[:, :, vsel, :, :]
        return Fnn.pad(z, (0, 0, self.u_lo, self.u_pad, self.v0, self.v_pad))

    @property
    def shape(self):
        return (self.nvw, self.u_hi - self.u_lo, self.W)

    def ratio(self):
        return float(np.prod(self.shape)) / (self.nview * self.nu * self.nv)


def masked_ops(F0, A0, mask, win=None):
    if win is None:
        m = mask if torch.is_tensor(mask) else torch.from_numpy(mask)
        m = m.to(dtype=torch.float32)
        while m.dim() < 5:
            m = m[None]
        return (lambda f: F0(f) * m), (lambda h: A0(h * m))
    mb = win.m_box
    return ((lambda f: win.crop(F0(f)) * mb),
            (lambda h: A0(win.scatter(h * mb))))
