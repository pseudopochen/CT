# Third-party components and licences

This repository's own code is MIT-licensed (see `LICENSE`). It **does not bundle** any of the
packages below; you install them yourself. Their licences apply to them, not to this code.

| Package | Licence | How it is used |
|---|---|---|
| [ASTRA Toolbox](https://github.com/astra-toolbox/astra-toolbox) | GPL-3.0 | Cone-beam forward / back projection (imported at run time, not distributed here). If you redistribute a combined work that includes ASTRA (e.g. a container image), the GPL-3.0 terms apply to that distribution. |
| [ODL](https://github.com/odlgroup/odl) | MPL-2.0 | Geometry and operator-norm helpers. |
| [PyTorch](https://pytorch.org) | BSD-3-Clause | Network and GPU arrays. |
| NumPy, SciPy | BSD-3-Clause | Numerics. |
| [pydicom](https://github.com/pydicom/pydicom) | MIT | Reading DICOM and DICOM-CT-PD files. |

## Bundled data file

`hlpd/data/DICOM-CT-PD-dict_v10-Matlab-DICOM-CTPD-data-dict.txt` is the DICOM-CT-PD data dictionary
distributed with the LDCT-and-Projection-Data collection (McCollough et al., The Cancer Imaging Archive,
doi:10.7937/9npb-2637) under **CC BY 3.0**. It is redistributed unmodified with this attribution.

## Training data

The model weights were trained on the Mayo Clinic **LDCT-and-Projection-Data** chest scans
(The Cancer Imaging Archive, doi:10.7937/9npb-2637, CC BY 4.0). No patient data are included in this
repository. Users must obtain the data from TCIA and follow its Data Usage Policy. Publications using
the data must cite the data set and acknowledge NIBIB grants EB017095 and EB017185 (C. McCollough, PI).
