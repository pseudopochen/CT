# Validation of this package

`hlpd/_core` was extracted from the research code that produced the paper's results (`deploy3d.py`, legacy LPD engine):
a call tracer recorded every function the research driver executes when reconstructing with the paper-2 model on one GE
and one Siemens scan, and only those functions (plus the constants and helpers they reference) were copied, verbatim.
Comments and docstrings were then removed (the build checks that the code's syntax tree is otherwise unchanged). Two lines were changed: the scan loader accepts input directories instead of a patient ID, and its index-cache file name
no longer contains the patient ID. The research data root in unused module constants was replaced by `/path/to/ct`.

**Gate (2026-12-16; rules fixed before the run).** The package, run from a copy with no access to the research code, was
compared with the research driver on the same slabs, in one job on one GPU (NVIDIA H100 80GB), with the paper-2 checkpoint
(`zsd2`, epoch 629), v2 geometry, GE and Siemens z-rescale off:

| check | data | result |
|---|---|---|
| G1 output identical, default settings (bf16, channel padding) | GE C098, C102; Siemens C012, C050; 6 slabs each | max \|ΔHU\| = 0 on all 24 slabs — **bit-identical** |
| G3 output identical, fp32 without padding | C098, 2 slabs | max \|ΔHU\| = 0 — **bit-identical** |
| G4 hygiene | all runs | no GPU out-of-memory messages; same slab centres and indices; no blank planes |
| G5 isolation | package runs | no module of the research code imported |

Verdict: **PASS (bitwise)**.

Reconstruction time in this run: about 1.6–2.1 s per slab on the H100 (after a one-off scan setup of about 30–40 s).

**Weights (2026-12-16).** The released checkpoints keep only the network weights and the eight settings the loader reads
(no optimiser, scheduler or random-number state, no file paths). Through this package, each released checkpoint (`zsd2`,
`zsd3`, epoch 629) reproduced the original training checkpoint **bit for bit** (max |ΔHU| = 0) on the same 4 patients × 6
slabs, with no GPU out-of-memory messages.
