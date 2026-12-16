"""hlpd._core.geomfix -- extracted from the research module `geomfix.py` (2026-12-16);
code verbatim, comments and docstrings removed.
Only the parts on the inference path are kept: flip_x, raw.
Copyright (c) 2026 The University of Wyoming. MIT licence (see LICENSE)."""
import json
import os
import numpy as np
TABLE = "/path/to/ct/derived/geomfix_table.json"
DU_MM = {"GE": 1.1103860745, "SI": 1.3737193110}
TARGET_CH = {("GE", "chest"): -1.5, ("GE", "liver"): -1.0, ("SI", "chest"): 0.0, ("SI", "liver"): 0.0}
_ENV = os.environ.get("LPD_GEOMFIX", "0")
ENABLED = _ENV in ("1", "3")
CYL = _ENV == "3"
VERSION = 3 if CYL else 2
ZFIX = os.environ.get("LPD_ZFIX_SI", "0") == "1"
ZFIX_MODEL = "/path/to/ct/derived/zfix_model.json"
_zm = None
_cylw = {}
_table = None
_specs = {}
_said = False


def raw(c, proj_dir, ang=0.0, dof=0.0):
    if not ENABLED:
        return {"v_flip": True, "flip_x": False, "ang": ang, "dof": dof, "enabled": False, "cyl_par": None}
    import glob
    import pydicom
    fs = sorted(glob.glob(os.path.join(proj_dir, "*.dcm"))) or sorted(glob.glob(os.path.join(proj_dir, "*")))
    d = pydicom.dcmread(fs[0], stop_before_pixels=True)
    ven = "SI" if "SIEMENS" in str(d.get("Manufacturer", "")).upper() else "GE" if str(d.get("Manufacturer", "")).upper().startswith("GE") else None
    pos = str(d.get("PatientPosition", ""))
    if ven is None or pos not in ("FFS", "HFS") or (pos == "HFS" and ven != "SI"):
        raise RuntimeError(f"geomfix: {d.get('Manufacturer')} {pos} was never measured: refusing to guess a geometry")
    fam = "liver" if "/liver/" in os.path.abspath(proj_dir) else "chest"
    s = {"v_flip": float(c.get("z_sign", 1.0)) > 0, "flip_x": pos == "HFS", "ang": 0.0, "dof": TARGET_CH[(ven, fam)] * DU_MM[ven],
         "enabled": True, "vendor": ven, "family": fam, "position": pos, "version": VERSION,
         "cyl_par": (float(c["sdd"]), float(c["row_spacing"]), float(c["central_row"]), TARGET_CH[(ven, fam)] * DU_MM[ven]) if CYL else None}
    print(f"[geomfix] ON raw v{VERSION}: {ven} {fam} {pos} z_sign {c.get('z_sign', 1.0):+.0f} -> v_flip {s['v_flip']} flip_x {s['flip_x']} det {s['dof']:+.3f} mm", flush=True)
    return s
VERSION_2D = 1
_hfs2d = {}


def flip_x(a, rs):
    return np.ascontiguousarray(a[::-1]) if rs["flip_x"] else a
