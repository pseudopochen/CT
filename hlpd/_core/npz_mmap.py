"""hlpd._core.npz_mmap -- extracted from the research module `npz_mmap.py` (2026-12-16);
code verbatim, comments and docstrings removed.
Only the parts on the inference path are kept: member_offset, mmap_member, subset.
Copyright (c) 2026 The University of Wyoming. MIT licence (see LICENSE)."""
import struct
import zipfile
import numpy as np
_LFH = "<IHHHHHIIIHH"
_LFH_NAME_LEN, _LFH_EXTRA_LEN = 9, 10


def member_offset(path, member):
    with zipfile.ZipFile(path) as zf:
        info = zf.getinfo(member)
    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(
            f"{path}:{member} has compress_type {info.compress_type}; only STORED (0) "
            f"members can be memory-mapped. This store was written compressed -- read it "
            f"with np.load instead, or rebuild it with np.savez.")
    with open(path, "rb") as fh:
        fh.seek(info.header_offset)
        hdr = struct.unpack(_LFH, fh.read(30))
        fh.seek(info.header_offset + 30 + hdr[_LFH_NAME_LEN] + hdr[_LFH_EXTRA_LEN])
        ver = np.lib.format.read_magic(fh)
        reader = (np.lib.format.read_array_header_1_0 if ver == (1, 0)
                  else np.lib.format.read_array_header_2_0)
        shape, fortran, dtype = reader(fh)
        return fh.tell(), shape, dtype, fortran


def mmap_member(path, member):
    off, shape, dtype, fortran = member_offset(path, member)
    return np.memmap(path, dtype=dtype, mode="r", offset=off, shape=shape,
                     order="F" if fortran else "C")


def subset(path, member, J):
    mm = mmap_member(path, member)
    out = np.ascontiguousarray(mm[J])
    del mm
    return out
