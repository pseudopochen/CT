"""hlpd._core.ctpd_rebin -- extracted from the research module `ctpd_rebin.py` (2026-12-16);
code verbatim, comments and docstrings removed.
Only the parts on the inference path are kept: _f32, _mu_water, _mu_water_checked, _u16, _view_header, calibrate_z_mapping, decimate_ffs, index_series, load_view, read_series_constants.
Copyright (c) 2026 The University of Wyoming. MIT licence (see LICENSE)."""
import os
import glob
import json
import numpy as np
import pydicom
from multiprocessing import Pool
from hlpd._core import ctpd_dict as ctpd_dict


def _f32(dcm, tag):
    return ctpd_dict.read(dcm, tag)


def _u16(dcm, tag):
    return ctpd_dict.read(dcm, tag)
MU_WATER_DEFAULT = 0.0186


def _mu_water_checked(dcm):
    try:
        v = ctpd_dict.read(dcm, (0x7041, 0x1001))
        v = float(v[0] if isinstance(v, (list, tuple)) else v)
        if 0.005 < v < 0.05:
            return v, True
    except Exception:
        pass
    return _mu_water(dcm), False


def _mu_water(dcm):
    try:
        v = ctpd_dict.read(dcm, (0x7041, 0x1001))
        v = float(v[0] if isinstance(v, (list, tuple)) else v)
        if 0.005 < v < 0.05:
            return v
        raise ValueError(f"implausible mu_water {v!r}")
    except Exception as e:
        ven = str(getattr(dcm, "Manufacturer", "?")).strip().upper()
        if ven.startswith("SIEMENS"):
            print(f"  [mu_water] !! tag unreadable ({e}) on a SIEMENS series -- "
                  f"falling back to the GE value {MU_WATER_DEFAULT}, which is "
                  f"WRONG by 3.2%. Pass it explicitly.")
        else:
            print(f"  [mu_water] tag unreadable ({e}); using {MU_WATER_DEFAULT}")
        return MU_WATER_DEFAULT


def read_series_constants(dcm):
    sdd = _f32(dcm, (0x7031, 0x1031))
    ch_spacing, row_spacing = _f32(dcm, (0x7029, 0x1002)), _f32(dcm, (0x7029, 0x1006))
    central = ctpd_dict.read(dcm, (0x7031, 0x1033))
    return {
        "sid": _f32(dcm, (0x7031, 0x1003)),
        "sdd": sdd,
        "n_channels": _u16(dcm, (0x7029, 0x1011)),
        "n_rows": _u16(dcm, (0x7029, 0x1010)),
        "ch_spacing": ch_spacing,
        "row_spacing": row_spacing,
        "central_channel": central[0],
        "central_row": central[1],
        "views_per_rot": _u16(dcm, (0x7033, 0x1013)),
        "ffs": ctpd_dict.read(dcm, (0x7033, 0x100E)),
        "mu_water": _mu_water_checked(dcm)[0],
        "mu_water_ok": _mu_water_checked(dcm)[1],
        "z_sign": 1.0,
        "z_offset": 0.0,
    }


def calibrate_z_mapping(constants, table, img_dir, verbose=True):
    import pydicom as _pyd
    zs = []
    for f in glob.glob(os.path.join(img_dir, "*.dcm")):
        d = _pyd.dcmread(f, stop_before_pixels=True,
                         specific_tags=["ImagePositionPatient"])
        zs.append(float(d.ImagePositionPatient[2]))
    iz = np.asarray(sorted(zs))
    pz = np.asarray([r[3] for r in table])
    lo, hi = pz.min(), pz.max()

    best = None
    for sign in (1.0, -1.0):
        frac = float(np.mean((sign * iz >= lo) & (sign * iz <= hi)))
        if best is None or frac > best[1]:
            best = (sign, frac)
    sign, frac = best
    if frac < 0.90:
        raise ValueError(
            f"no z mapping puts the image range inside the projection range "
            f"(best sign {sign:+.0f} covers only {frac*100:.1f}%). Refusing to "
            f"guess -- a wrong mapping silently rebins the wrong anatomy.")
    constants["z_sign"], constants["z_offset"] = sign, 0.0
    if verbose:
        print(f"  [z-map] image z -> projection z: sign {sign:+.0f} "
              f"({frac*100:.1f}% of slices inside projection range)")
    return constants


def _view_header(path):
    d = pydicom.dcmread(path, stop_before_pixels=True)
    return (path, int(d.InstanceNumber),
            _f32(d, (0x7031, 0x1001)),
            _f32(d, (0x7031, 0x1002)),
            _f32(d, (0x7033, 0x100C)),
            _f32(d, (0x7033, 0x100D)))


def index_series(series_dir, cache_path=None, workers=8, allow_ffs=False):
    if cache_path and os.path.exists(cache_path):
        with open(cache_path) as fh:
            blob = json.load(fh)
        table = [tuple(r) for r in blob["table"]]
        if table and len(table[0]) >= 6:
            cons = blob["constants"]
            if "mu_water" not in cons or not cons.get("mu_water_ok"):
                _v, _ok = _mu_water_checked(pydicom.dcmread(
                    table[0][0], stop_before_pixels=True))
                cons["mu_water"], cons["mu_water_ok"] = _v, _ok
                if cache_path:
                    blob["constants"] = cons
                    with open(cache_path, "w") as fh:
                        json.dump(blob, fh)
            return cons, table
        print(f"  [cache] {cache_path} predates FFS fields -- rebuilding")

    files = glob.glob(os.path.join(series_dir, "*.dcm"))
    probe = pydicom.dcmread(files[0], stop_before_pixels=True)
    constants = read_series_constants(probe)
    if constants["ffs"] != "FFSNONE" and not allow_ffs:
        raise NotImplementedError(
            f"{series_dir}: flying focal spot mode {constants['ffs']} not supported yet "
            "(Siemens scans); use the GE patients first, or pass allow_ffs=True "
            "to rebin WITHOUT focal-spot compensation (see note below).")
    if constants["ffs"] != "FFSNONE":
        print(f"  [ffs] {constants['ffs']}: rebinning WITHOUT focal-spot "
              f"compensation (approximation — validate before trusting)")

    with Pool(workers) as pool:
        rows = pool.map(_view_header, files, chunksize=64)
    table = sorted(rows, key=lambda r: r[1])

    if cache_path:
        with open(cache_path, "w") as fh:
            json.dump({"constants": constants, "table": table}, fh)
    return constants, table


def decimate_ffs(constants, table, tol=1e-3):
    if not table or len(table[0]) < 6:
        raise ValueError("table lacks FFS fields; delete the cache and re-index")
    keep = [r for r in table if abs(r[5]) < tol and abs(r[4]) < tol]
    if not keep:
        raise ValueError("decimate_ffs kept 0 views")
    c = dict(constants)
    frac = len(keep) / len(table)
    c["views_per_rot"] = int(round(constants["views_per_rot"] * frac))
    c["d_phi"] = constants.get("d_phi", 0.0) / max(frac, 1e-9)
    c["ffs"] = "FFSNONE_DECIMATED"
    return c, keep


def load_view(path):
    d = pydicom.dcmread(path)
    return (d.pixel_array.astype(np.float32) * float(d.RescaleSlope)
            + float(d.RescaleIntercept))
