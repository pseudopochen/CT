# Model card — 3D hybrid learned primal-dual (paper-2 model)

**Status: research use only. Not a medical device. Not for diagnosis or treatment.**

## Model

- Architecture: unrolled learned primal-dual, 10 iterations, 3D convolutions (width 32), operating on thin helical slabs
  (one slab per image slice, ±17.5 mm grid, 1 mm planes) with ASTRA cone-beam forward/back projection of the measured rays.
- Training: 73 chest patients (GE and Siemens) from the Mayo LDCT-and-Projection-Data set, measured full-dose projections
  and noise-inserted low-dose versions; target = the vendor's full-dose image inside its field of view and full-dose
  WFBP outside ("hybrid" target), 630 epochs. Two seeds were trained (`zsd2`, `zsd3`).
- Geometry convention: "v2" geometry corrections (detector row order, head-first mirroring); no GE / Siemens z-rescale —
  the inference code applies exactly this convention.

## Validated scope

16 held-out chest patients (8 GE, 8 Siemens), doses 100 % to 5 % (noise inserted into the measured projections),
125 test slabs, scored on the centre plane against the vendor's full-dose images by zonal Pearson correlation and contrast
slope (1.00 = perfect contrast) in central (r < 80 mm), peripheral (r > 120 mm) and lung zones.

Selected results (unsmoothed; LPD = mean of the two seeds × last four checkpoints; comparator = best CGLS setting chosen per
cell on the test set, which favours the comparator). corr / slope:

| dose | vendor | central LPD | central CGLS | peripheral LPD | peripheral CGLS | lung LPD | lung CGLS |
|---|---|---|---|---|---|---|---|
| 100 % | GE | 0.978 / 1.00 | 0.931 / 0.99 | 0.978 / 1.00 | 0.919 / 0.93 | 0.889 / 0.87 | 0.745 / 0.79 |
| 100 % | Siemens | 0.891 / 0.86 | 0.857 / 0.79 | 0.905 / 0.89 | 0.862 / 0.71 | 0.814 / 0.81 | 0.728 / 0.66 |
| 10 % | GE | 0.953 / 0.98 | 0.896 / 0.96 | 0.957 / 0.98 | 0.867 / 0.90 | 0.781 / 0.77 | 0.647 / 0.70 |
| 10 % | Siemens | 0.844 / 0.83 | 0.783 / 0.76 | 0.879 / 0.86 | 0.780 / 0.63 | 0.702 / 0.69 | 0.602 / 0.58 |
| 5 % | GE | 0.941 / 0.98 | 0.873 / 0.96 | 0.945 / 0.96 | 0.827 / 0.89 | 0.742 / 0.73 | 0.617 / 0.68 |
| 5 % | Siemens | 0.824 / 0.82 | 0.756 / 0.75 | 0.863 / 0.85 | 0.739 / 0.60 | 0.654 / 0.65 | 0.559 / 0.56 |

A single checkpoint differs from the seed/checkpoint mean by less than the seed spread (≤ 0.004 in correlation).
Reconstruction took under 5 s per slab on the test GPUs.

## Limitations and known failures

- **Lesion detectability did not improve** over the conventional methods in the paper's observer study; higher image
  fidelity must not be read as better diagnostic performance.
- **Noise texture differs** from conventional reconstruction (coarser-grained than CGLS on GE, finer-grained on Siemens).
- **Scope:** chest scans of the two scanner families in the data set, at their protocols. Other anatomy, scanners, pitch,
  collimation or kVp are untested or known to fail:
  - zero-shot on **liver** scans, Siemens contrast slopes overshoot (1.08–1.11);
  - on some **low-pitch** liver acquisitions the reconstruction fails (per-plane coverage differs from training);
  - a model trained on one vendor does not transfer to the other (measured with related models).
- Head-first Siemens scans and z-alignment corrections newer than the model are not supported.
- The model can produce plausible-looking structure that is not in the data (hallucination); the paper's hallucination
  analysis is the only safety evaluation performed.

## Data and licence

Training data: Mayo Clinic LDCT-and-Projection-Data, The Cancer Imaging Archive, doi:10.7937/9npb-2637, CC BY 4.0.
No patient data are distributed here. Code: MIT. Weights (`weights/`): released under CC BY 4.0 with attribution to this repository,
the paper and the data set.
