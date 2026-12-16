# CT — 3D hybrid learned primal-dual reconstruction for helical CT

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25303319.svg)](https://doi.org/10.5281/zenodo.25303319)

Inference code and (from the paper's release) model weights for a **three-dimensional learned primal-dual (LPD)
reconstructor** trained on *measured* helical chest CT projections from two vendors (GE and Siemens) in the Mayo Clinic
LDCT-and-Projection-Data set.

> **Research use only.** This is not a medical device and has not been cleared or approved for clinical use.
> Do not use it for diagnosis or treatment decisions. Read [`MODEL_CARD.md`](MODEL_CARD.md) for what it was validated on
> and where it is known to fail.

The network reconstructs one thin axial slab per image slice directly from the raw cone-beam projections (DICOM-CT-PD
format), alternating learned updates with the measured-data forward and back projections (ASTRA), and returns the slab's
centre plane in Hounsfield units on the vendor's image grid.

## Requirements

- Linux and one NVIDIA GPU with CUDA (this package was validated on the GPU named in [`VALIDATION.md`](VALIDATION.md)).
- Python ≥ 3.10, PyTorch ≥ 2.1, NumPy, SciPy, pydicom, [ODL](https://github.com/odlgroup/odl) ≥ 1.0,
  [ASTRA Toolbox](https://github.com/astra-toolbox/astra-toolbox) ≥ 2.1 with CUDA (install from conda:
  `conda install -c astra-toolbox -c nvidia astra-toolbox`).

```bash
pip install -e .        # installs hlpd and the pip-installable dependencies; install ASTRA separately (see above)
```

## Data

Download a chest case from [TCIA LDCT-and-Projection-Data](https://doi.org/10.7937/9npb-2637) (CC BY 4.0). Each case has
a full-dose and a low-dose **projection** series (DICOM-CT-PD) and image series. You need:

- the projection series to reconstruct (full or low dose), and
- one image series of the same scan — only its **headers** are read, to define the slice positions and the image grid.

## Usage

```bash
python -m hlpd.infer --proj <projection series dir> --img <image series dir> \
    --ckpt weights/zsd2/ep629.pt --out <output dir>
```

Output: `<out>/recon.npz` with `hu` (slabs × n × n, HU, float32), `zc` (slab centre z, mm, image frame),
`pixel_spacing_mm`, `recon_diameter_mm`, and `<out>/recon.json` with run metadata and timings.
Options: `--max-slabs N`, `--zc z1,z2,...` (specific slab centres), `--amp fp32`, `--pad none`.

**Weights:** `weights/zsd2/` and `weights/zsd3/` (two training seeds, epoch 629; CC BY 4.0, see [`weights/README.md`](weights/README.md)).

Each checkpoint directory must contain its `same_rays.json` (the model's ray-selection convention); the geometry
convention is read from the checkpoint itself.

## Validation of this package

`hlpd/_core` is extracted **verbatim** (function by function) from the research code that produced the paper's results,
keeping only the inference path; each module's header names its source. The package was gated against the research
driver on four test patients (two per vendor): see [`VALIDATION.md`](VALIDATION.md).

## Citing

If you use this code or the weights, please cite this release, doi:[10.5281/zenodo.25303319](https://doi.org/10.5281/zenodo.25303319)
(v0.1; see [`CITATION.cff`](CITATION.cff)), the paper once published, and the data set:

> McCollough C, Chen B, Holmes III D R, Duan X, Yu Z, Yu L, Leng S, Fletcher J. Low Dose CT Image and Projection Data
> (LDCT-and-Projection-data) (Version 8) [dataset]. The Cancer Imaging Archive. https://doi.org/10.7937/9npb-2637

and acknowledge NIBIB grants EB017095 and EB017185 (C. McCollough, PI), as the data set's terms require.

## Licence

Code: MIT (see [`LICENSE`](LICENSE)), © 2026 The University of Wyoming. Third-party packages are not bundled; ASTRA is
GPL-3.0 — see [`THIRD_PARTY.md`](THIRD_PARTY.md).
