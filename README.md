# tsd_algorithms

![Video of a lava lamp beside TD-DIP reconstructions of the same 360 measured views at five temporal resolutions](docs/lava_abstract.gif)

TD-DIP on 360 measured cone-beam views of the LavaLamp dataset, in real time beside a video of the experiment. Each column bins the same views into a different number of frames $T$ with one `rebin` call, $b$ being the views per frame. The bar under each rendering marks the part of the 14.4 s scan the current frame stands for. Renderings follow the video camera, slices stay fixed to the rotating lamp. The detector sees only the top of the lower wax blob, so it looks smaller than in the video.

[tsd_algorithms](https://github.com/ezdetum/tsd_algorithms) implements dynamic tomography reconstruction algorithms on top of [tomosipo_dynamic](https://github.com/ezdetum/tomosipo_dynamic).

Current algorithms:

- **MIRT** — Motion compensated Iterative Reconstruction Technique. Nguyen, Anh-Tuan, et al. "MIRT: a simultaneous reconstruction and affine motion compensation technique for four dimensional computed tomography (4DCT)." arXiv:2402.04480 (2024).
- **TD-DIP** — Time-Dependent Deep Image Prior. Yoo, Jaejun, et al. "Time-dependent deep image prior for dynamic MRI." IEEE Transactions on Medical Imaging 40.12 (2021): 3337-3348.
- **DDS** — Decomposed Diffusion Sampler. Chung, Hyungjin, et al. "Decomposed diffusion sampler for accelerating large-scale inverse problems." ICLR (2024).

## Usage

```python
import numpy as np
import tomosipo_dynamic as tsd
from tsd_algorithms import mirt

# 720 views binned into 16 frames of a 256^3 volume
sg = tsd.scan(num_views=720, angular_increment=2 * np.pi / 720,
              is_rotational=True, pg_type="parallel", det_shape=(256, 256))
sg.rebin(bin_size=45)
tsvg = tsd.time_stacked_volume(num_bins=sg.num_bins, shape=(256, 256, 256))
A = tsd.dynamicoperator(tsvg, sg, devices=[0])

# y holds the measured projections, one frame per time bin
recon, opt_vars, solver = mirt(A, y, config_path="config.yaml")
```

Every algorithm shares the same entry point, so `tddip` and `dds` are called the same way. Example configs live in [configs/](configs/).

Building the operator with `devices=[0, 1, 2, 3]` spreads the reconstruction across those GPUs, with no change to the algorithm.

This README is intentionally minimal and will be expanded.
