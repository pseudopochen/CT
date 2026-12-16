"""hlpd.infer -- reconstruct a helical CT scan with the 3D hybrid learned primal-dual (LPD) network.

Input: one Mayo-format DICOM-CT-PD projection series (full dose or low dose) and the HEADERS of an image series of the same
scan (slice positions, pixel spacing, reconstruction diameter = the target grid; image pixels are never read).
Output: one thin slab per image slice, each reconstructed from the measured projections and reduced to its centre plane,
written as HU planes to <out>/recon.npz.

This is the inference path of the research code `deploy3d.py --recon lpd --engine legacy`, extracted verbatim into
hlpd/_core (see each module's header) and gated against it (tests/gate_vs_deploy3d.py).

    python -m hlpd.infer --proj <projection dir> --img <image dir> --ckpt weights/zsd2/ep629.pt --out <out dir>

RESEARCH USE ONLY. Not a medical device; not for diagnosis. See MODEL_CARD.md for the validated scope and known failures.
"""
import argparse
import json
import os
import socket
import sys
import tempfile
import time

import numpy as np
import torch


def _geometry_from_ckpt(path):
    """The geometry convention the checkpoint was trained in (its recorded args): 0 = legacy, 2 = v2 fixes, 3 = v3.
    The _core geometry module reads LPD_GEOMFIX at import, so this must run before any hlpd._core import."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    ca = ck.get("args") or {}
    ca = ca if isinstance(ca, dict) else vars(ca)
    return int(ca.get("geomfix_version") or 2) if ca.get("geomfix") else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--proj", required=True, help="DICOM-CT-PD projection series directory (the series to reconstruct)")
    ap.add_argument("--img", required=True, help="image series directory of the same scan (headers only: target grid)")
    ap.add_argument("--ckpt", required=True, help="model checkpoint; its directory must hold same_rays.json for a same-rays model")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--amp", choices=("bf16", "fp32"), default="bf16", help="network precision (bf16 = the validated setting)")
    ap.add_argument("--pad", choices=("pad8cl", "none"), default="pad8cl",
                    help="pad8cl: channels zero-padded to x8 + channels_last (faster; same maths, not bitwise)")
    ap.add_argument("--max-slabs", type=int, default=0, help="reconstruct only the first N slabs (0 = all)")
    ap.add_argument("--zc", default=None, help="comma-separated slab centres (image z, mm) to reconstruct instead of all")
    a = ap.parse_args(argv)
    t_start = time.perf_counter()
    if not torch.cuda.is_available():
        sys.exit("a CUDA GPU is required (ASTRA cone-beam projectors)")

    gv = _geometry_from_ckpt(a.ckpt)
    os.environ["LPD_GEOMFIX"] = {0: "0", 2: "1", 3: "3"}[gv]
    if gv == 3:
        sys.exit("this release supports checkpoints trained in the v2 geometry (or legacy); v3 models use a different engine")

    from hlpd._core import deploy as DP                    # noqa: E402  (after LPD_GEOMFIX is set)
    from hlpd._core import panel as P                      # noqa: E402

    # The released models were trained on stores built WITHOUT the GE / Siemens z-rescale: deploy in that geometry.
    DP.GE_ZRESCALE, DP.SI_ZRESCALE, DP.ZFIX_SI_REQUESTED = "off", "off", False
    os.makedirs(a.out, exist_ok=True)
    DP.D = tempfile.mkdtemp(prefix="hlpd_index_", dir=a.out)  # series index cache (deploy3d kept it under its data root)
    dev = torch.device("cuda")
    marks = []

    def tlog(what, t0):
        dt = time.perf_counter() - t0
        marks.append((what, round(dt, 3)))
        print(f"[time] {what}: {dt:.2f} s", flush=True)

    print(f"=== {torch.cuda.get_device_name(0)} | {socket.gethostname()} | amp {a.amp} pad {a.pad} | geometry "
          f"{ {0: 'legacy', 2: 'v2'}[gv] }", flush=True)
    t = time.perf_counter()
    net = P.load_model(a.ckpt, dev)
    fov = float(getattr(net, "_fov_wide", 0.0) or 0.0)
    DP._LPD_SR[0] = bool(P._ckpt_same_rays(a.ckpt))
    if DP._LPD_SR[0] and (int(getattr(net, "_x0_cg", 0) or 0) or P._ckpt_learned_op(a.ckpt)):
        sys.exit("same-rays model with x0-cg / learned operator: not supported")
    if a.pad != "none":
        from hlpd._core.model_pad import PaddedLPD3D
        net = PaddedLPD3D(net, channels_last=True, fused=False)
    tlog("model load", t)

    scan = DP.Scan((a.img, a.proj, a.proj), "fd", "default", tlog)
    items = list(scan.centers)
    if a.zc:
        want = [float(z) for z in a.zc.split(",")]
        items = []
        for z in want:
            j = int(np.argmin(np.abs(np.asarray(scan.centers) - z)))
            if abs(scan.centers[j] - z) > 1e-3:
                sys.exit(f"--zc {z}: not a slab centre of this scan (nearest {scan.centers[j]:.2f})")
            items.append(scan.centers[j])
    if a.max_slabs:
        items = items[:a.max_slabs]

    # kept index of each slab among ALL slab centres of the scan (= the seed index the research driver gives it)
    allc = list(scan.centers)
    kept, kk = {}, 0
    for zc in allc:
        zs_, meta_ = DP.slab_meta(scan.rows, zc - DP.SLAB_MM / 2, zc + DP.SLAB_MM / 2)
        ok_ = meta_ is not None and len(zs_) >= 3
        if ok_:
            dz_ = float(np.diff(zs_).mean())
            i0_ = int(np.argmin(np.abs(zs_ - zc)))
            ok_ = ((zs_[-1] - zs_[0]) >= DP.SLAB_MM - 2.0 * dz_ and abs(zs_[i0_] - zc) <= 0.01
                   and min(i0_, len(zs_) - 1 - i0_, int(np.floor(DP.SLAB_MM / 2 / dz_))) >= 1)
        kept[float(zc)] = kk
        kk += int(ok_)

    t = time.perf_counter()
    first = None
    for zc in allc:                       # operator norm from the scan's first valid slab, as the research driver
        first = scan.slab_dict(zc)
        if first is not None:
            break
    opn = DP.opn_of(first)
    tlog(f"operator norm {opn:.4f}", t)

    planes, zcs, ks, trec = [], [], [], []
    for zc in items:
        d = scan.slab_dict(zc)
        if d is None:
            print(f"[slab] zc {zc:+8.2f}: skipped (slab does not fit the image series)", flush=True)
            continue
        k = kept[float(zc)]
        t0 = time.perf_counter()
        st = DP.setup_lpd(d, k, opn, scan.mu, dev, fov, 0.0)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        x = DP.solve_lpd(net, st, a.amp)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        planes.append(x)
        zcs.append(float(zc))
        ks.append(k)
        trec.append(t2 - t1)
        print(f"[slab {k:3d}] zc {zc:+8.2f} | setup {t1 - t0:.3f} s | recon {t2 - t1:.3f} s | mean {x.mean():.1f} HU", flush=True)
    ps, n, recon_d = float(first["ps"]), int(first["space_shape"][0]), float(first["recon_d"])
    np.savez(os.path.join(a.out, "recon.npz"), hu=np.stack(planes).astype(np.float32), zc=np.array(zcs), k=np.array(ks),
             pixel_spacing_mm=ps, n=n, recon_diameter_mm=recon_d, space_lo_xy=np.asarray(first["space_lo"][:2]))
    meta = {"proj": os.path.abspath(a.proj), "img": os.path.abspath(a.img), "ckpt": os.path.abspath(a.ckpt), "amp": a.amp,
            "pad": a.pad, "geometry": gv, "same_rays": DP._LPD_SR[0], "slabs": len(planes), "opn": opn,
            "recon_s_median": float(np.median(trec)) if trec else None, "phases": marks,
            "wall_s": time.perf_counter() - t_start, "gpu": torch.cuda.get_device_name(0)}
    json.dump(meta, open(os.path.join(a.out, "recon.json"), "w"), indent=1)
    print(f"=== {len(planes)} slabs -> {os.path.join(a.out, 'recon.npz')} | wall {meta['wall_s']:.1f} s", flush=True)


if __name__ == "__main__":
    main()
