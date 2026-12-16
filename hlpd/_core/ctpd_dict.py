"""hlpd._core.ctpd_dict -- extracted from the research module `ctpd_dict.py` (2026-12-16);
code verbatim, comments and docstrings removed.
Only the parts on the inference path are kept: Entry, _find_dict, decode, load, read.
Copyright (c) 2026 The University of Wyoming. MIT licence (see LICENSE)."""
import os
import re
import sys
import struct
import functools
DICT_NAME = "DICOM-CT-PD-dict_v10-Matlab-DICOM-CTPD-data-dict.txt"


def _find_dict():
    cands = [os.environ.get("CTPD_DICT_PATH")]
    cands.append(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "docs", DICT_NAME))
    for d in sys.path:
        if d:
            cands.append(os.path.join(d, "docs", DICT_NAME))
    for c in cands:
        if c and os.path.exists(c):
            return c
    raise FileNotFoundError(
        f"{DICT_NAME} not found. Looked beside {__file__}, then on sys.path. "
        f"Set CTPD_DICT_PATH, or copy docs/ alongside a code snapshot.")
DICT_PATH = _find_dict()
PRIVATE_CREATORS = ("CT IMG ACQUISITION", "CtProjectionData-MayoClinc-v1")
CTPD_GROUPS = (0x7029, 0x7031, 0x7033, 0x7037, 0x7039, 0x7041)
_LINE = re.compile(r"^\(([0-9A-Fa-f]{4}),\s*([0-9A-Fa-f]{4})\)\s+"
                   r"([A-Zx][A-Zx])\s+(\S+)\s+(\S+)\s*$")
_BINARY = {
    "FL": ("<f", float), "FD": ("<d", float),
    "US": ("<H", int),   "SS": ("<h", int),
    "UL": ("<L", int),   "SL": ("<l", int),
    "AT": ("<HH", tuple),
}
_TEXT_NUM = {"DS": float, "IS": int}


class Entry(tuple):
    __slots__ = ()

    def __new__(cls, vr, name, vm):
        return super().__new__(cls, (vr, name, vm))

    vr = property(lambda s: s[0])
    name = property(lambda s: s[1])
    vm = property(lambda s: s[2])

    @property
    def is_multi(self):
        return self.vm != "1"


@functools.lru_cache(maxsize=1)
def load(path=DICT_PATH):
    out = {}
    with open(path, "r", errors="replace") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if not line or line.lstrip().startswith("#"):
                continue
            m = _LINE.match(line.strip())
            if not m:
                continue
            g, e, vr, name, vm = m.groups()
            out[(int(g, 16), int(e, 16))] = Entry(vr, name, vm)
    if not out:
        raise ValueError(f"{path}: no dictionary entries parsed")
    return out
_registered = False


def decode(vr, raw, vm="1"):
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        if vr in _TEXT_NUM and isinstance(raw, str):
            return _TEXT_NUM[vr](raw.strip())
        return raw
    b = bytes(raw)
    if vr in _BINARY:
        fmt, cast = _BINARY[vr]
        n = struct.calcsize(fmt)
        if len(b) % n:
            raise ValueError(f"VR {vr}: {len(b)} bytes is not a multiple of {n}")
        vals = [cast(v[0]) if len(v) == 1 else cast(v)
                for v in struct.iter_unpack(fmt, b)]
    else:
        s = b.decode("ascii", errors="replace").rstrip("\x00").strip()
        if vr in _TEXT_NUM:
            vals = [_TEXT_NUM[vr](p) for p in s.split("\\") if p.strip()]
        else:
            vals = [p.strip() for p in s.split("\\")]
    if vm == "1":
        if len(vals) != 1:
            raise ValueError(f"VR {vr} VM 1 but decoded {len(vals)} values")
        return vals[0]
    return vals


def read(ds, tag, default=KeyError):
    en = load().get(tuple(tag))
    if en is None:
        raise KeyError(f"({tag[0]:04X},{tag[1]:04X}) is not in {os.path.basename(DICT_PATH)}")
    try:
        raw = ds[tag].value
    except KeyError:
        if default is KeyError:
            raise
        return default
    return decode(en.vr, raw, en.vm)
