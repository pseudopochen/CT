"""hlpd._core.model_pad -- extracted from the research module `lpd3d_pad.py` (2026-12-16);
code verbatim, comments and docstrings removed.
Only the parts on the inference path are kept: PaddedLPD3D, _args, _block, _cblock, _pad_seq, _up.
Copyright (c) 2026 The University of Wyoming. MIT licence (see LICENSE)."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from hlpd._core import model as _B


def _up(n, mult):
    return -(-n // mult) * mult


def _pad_seq(seq, cin_p, w_p, cout_p, cl):
    out = []
    convs = [m for m in seq if isinstance(m, nn.Conv3d)]
    assert len(convs) == 3, seq
    shapes = [(w_p, cin_p), (w_p, w_p), (cout_p, w_p)]
    k = 0
    for m in seq:
        if isinstance(m, nn.Conv3d):
            co, ci = shapes[k]
            k += 1
            c = nn.Conv3d(ci, co, m.kernel_size, padding=m.padding, bias=m.bias is not None).to(m.weight.device)
            with torch.no_grad():
                c.weight.zero_()
                c.weight[:m.out_channels, :m.in_channels] = m.weight
                if m.bias is not None:
                    c.bias.zero_()
                    c.bias[:m.out_channels] = m.bias
            out.append(c)
        else:
            assert isinstance(m, nn.PReLU) and m.num_parameters == 1, m
            out.append(m)
    s = nn.Sequential(*out)
    return s.to(memory_format=torch.channels_last_3d) if cl else s


def _block(x, w0, b0, a0, w1, b1, a1, w2, b2):
    z = F.conv3d(x, w0, None, padding=1)
    y = F.prelu(z + b0.to(z.dtype).view(1, -1, 1, 1, 1), a0.to(z.dtype))
    z = F.conv3d(y, w1, None, padding=1)
    y = F.prelu(z + b1.to(z.dtype).view(1, -1, 1, 1, 1), a1.to(z.dtype))
    z = F.conv3d(y, w2, None, padding=1)
    return x + (z + b2.to(z.dtype).view(1, -1, 1, 1, 1))
_CBLOCK = None


def _cblock():
    global _CBLOCK
    if _CBLOCK is None:
        _CBLOCK = torch.compile(_block, dynamic=True)
    return _CBLOCK


def _args(seq):
    return (seq[0].weight, seq[0].bias, seq[1].weight, seq[2].weight, seq[2].bias, seq[3].weight,
            seq[4].weight, seq[4].bias)


class PaddedLPD3D(nn.Module):
    def __init__(self, model, mult=8, channels_last=False, fused=False):
        super().__init__()
        if type(model) is not _B.LPD3D:
            raise TypeError(f"PaddedLPD3D supports plain LPD3D only, got {type(model).__name__}")
        st0 = model.steps[0]
        if st0.dual.mode != "conv3d":
            raise TypeError(f"dual mode {st0.dual.mode}: only conv3d is padded")
        ch = st0.dual.net[-1].out_channels
        w = st0.dual.net[0].out_channels
        if ch != 5 or st0.dual.net[0].in_channels != ch + 2 or st0.primal.net[0].in_channels != ch + 1:
            raise TypeError("unexpected channel layout")
        self.ch, self.cp, self.cl, self.fused = ch, _up(ch + 2, mult), channels_last, fused
        del w
        self.duals = nn.ModuleList(_pad_seq(s.dual.net, self.cp, _up(s.dual.net[0].out_channels, mult), self.cp,
                                            channels_last) for s in model.steps)
        self.primals = nn.ModuleList(_pad_seq(s.primal.net, self.cp, _up(s.primal.net[0].out_channels, mult), self.cp,
                                              channels_last) for s in model.steps)
        for k in ("_x0_cg", "_fov_wide"):
            if hasattr(model, k):
                setattr(self, k, getattr(model, k))
        self.eval()

    def _state(self, x):
        b, c, *sp = x.shape
        y = torch.zeros(b, self.cp, *sp, device=x.device, dtype=x.dtype)
        if self.cl:
            y = y.contiguous(memory_format=torch.channels_last_3d)
        y[:, :c] = x
        return y

    def forward(self, g, f0, h0, fwd, adj):
        c = self.ch
        f, h = self._state(f0), self._state(h0)
        for dn, pn in zip(self.duals, self.primals):
            h[:, c:c + 1] = fwd(f[:, 1:2].float().contiguous())
            h[:, c + 1:c + 2] = g
            h = _cblock()(h, *_args(dn)) if self.fused else h + dn(h)
            f[:, c:c + 1] = adj(h[:, 0:1].float().contiguous())
            f = _cblock()(f, *_args(pn)) if self.fused else f + pn(f)
        return f[:, 0:1].contiguous()
