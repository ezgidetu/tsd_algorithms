# tsd_algorithms

![Video of a lava lamp beside TD-DIP reconstructions of the same 360 measured views at five temporal resolutions](docs/lava_abstract.gif)

TD-DIP on 360 measured cone-beam views of the LavaLamp dataset, in real time beside a video of the experiment. Each column bins the same views into a different number of frames $T$ with one `rebin` call, $b$ being the views per frame. The bar under each rendering marks the part of the 14.4 s scan the current frame stands for. Renderings follow the video camera, slices stay fixed to the rotating lamp. The detector sees only the top of the lower wax blob, so it looks smaller than in the video.

[tsd_algorithms](https://github.com/ezgidetu/tsd_algorithms) is a modular framework for developing dynamic CT reconstruction algorithms on top of [tomosipo_dynamic](https://github.com/ezgidetu/tomosipo_dynamic). A method fills in a prior map and a data update, and the backbone provides frame batching, multi-GPU execution, regularizers, and checkpointing. The framework is described in [TomosipoDynamic: A native and unifying algorithm development framework for realistic dynamic CT reconstruction](https://arxiv.org/abs/2612.13229).

Current algorithms:

- **SAMCIRT** — Simultaneous Affine Motion-Compensated Image Reconstruction Technique, `mirt` in the code. Nguyen, Anh-Tuan, et al. "MIRT: a simultaneous reconstruction and affine motion compensation technique for four dimensional computed tomography (4DCT)." arXiv:2402.04480 (2024).
- **TD-DIP** — Time-Dependent Deep Image Prior. Yoo, Jaejun, et al. "Time-dependent deep image prior for dynamic MRI." IEEE Transactions on Medical Imaging 40.12 (2021): 3337-3348.
- **DDS** — Decomposed Diffusion Sampler. Chung, Hyungjin, et al. "Decomposed diffusion sampler for accelerating large-scale inverse problems." ICLR (2024).

## Citing

If you use `tomosipo_dynamic` and `tsd_algorithms` in scientific publications, we would appreciate citations of our paper using the following BibTeX entry:

``` bibtex
@Misc{demircan-tureyen-2026-tomosipodynamic,
  author          = {Demircan-Tureyen, Ezgi and Wang, Xinyuan and Lucka, Felix},
  title           = {{TomosipoDynamic}: A native and unifying algorithm development
                  framework for realistic dynamic {CT} reconstruction},
  year            = 2026,
  eprint          = {2612.13229},
  archivePrefix   = {arXiv},
  url             = {https://arxiv.org/abs/2612.13229},
}
```

## Installation

`tsd_algorithms` requires a CUDA GPU and builds on `tomosipo_dynamic`. Install the ASTRA-Toolbox, tomosipo 0.7.0, which is available as a git tag only, and `tomosipo_dynamic` before `tsd_algorithms`:

```
pip install astra-toolbox==2.5.0
pip install git+https://github.com/ahendriksen/tomosipo.git@v0.7.0
pip install git+https://github.com/ezgidetu/tomosipo_dynamic.git
pip install git+https://github.com/ezgidetu/tsd_algorithms.git
```

This also installs PyTorch, NumPy below version 2, PyYAML, h5py and scikit-image. The video prior of DDS-video ships with the package. The montages, the Zarr export and the napari viewer of `tsd_algorithms.viz` need the `viz` extra:

```
pip install "tsd_algorithms[viz] @ git+https://github.com/ezgidetu/tsd_algorithms.git"
```

The ImWIP motion model in [examples/motion_imwip.py](examples/motion_imwip.py) and the walnut movie script [examples/make_walnut_motion.py](examples/make_walnut_motion.py) need ImWIP, which is not on PyPI:

```
pip install git+https://github.com/RendersJens/ImWIP.git
```

Tested with ASTRA-Toolbox 2.5.0, tomosipo 0.7.0, PyTorch 2.2.0 under CUDA 11.8, NumPy 1.26.4 and Python 3.12.

## Usage

```python
import numpy as np
import tomosipo_dynamic as tsd
from tsd_algorithms import mirt
from motion_grid import TranslationMotionOperator   # examples/motion_grid.py

# 720 views binned into 16 frames of a 256^3 volume
sg = tsd.scan(num_views=720, angular_increment=2 * np.pi / 720,
              is_rotational=True, pg_type="parallel", det_shape=(256, 256))
sg.rebin(bin_size=45)
tsvg = tsd.time_stacked_volume(num_bins=sg.num_bins, shape=(256, 256, 256))
A = tsd.dynamicoperator(tsvg, sg, devices=[0])

# y holds the measured projections, one frame per time bin
recon, opt_vars, solver = mirt(A, y, config_path="config.yaml",
                               motion=TranslationMotionOperator((256, 256, 256)))
```

SAMCIRT also needs a motion model, which is user code. [examples/motion_grid.py](examples/motion_grid.py) translates on the voxel grid and [examples/motion_imwip.py](examples/motion_imwip.py) plugs in the ImWIP warping library.

Every algorithm shares the same entry point, so `tddip` and `dds_video` are called the same way. Example configs live in [tsd_algorithms/configs/](tsd_algorithms/configs/).

Building the operator with `devices=[0, 1, 2, 3]` spreads the reconstruction across those GPUs, with no change to the algorithm.

## Terminology

- **State** $s = (\theta, \{\phi_t\}, \{h_t\})$: what the solver carries from one iteration to the next. $\theta$ is shared by all frames and held in `time_invariant_params`, such as the reference volume of SAMCIRT or the network weights of TD-DIP. $\phi_t$ belongs to frame $t$ and is held in `time_variant_params[t]`, such as the motion parameters of SAMCIRT. $h_t$ is a per-frame hidden state that changes from one iteration to the next without being fitted to the data, such as the noisy iterate of a diffusion sampler.
- **Prior map** Ψ (`prior_map`): generates the frames $x_t$ from the state, for example by warping the reference volume (SAMCIRT) or by decoding a latent code with a network (TD-DIP).
- **Data-consistency map** Γ (`data_consistency_map`): updates $\theta$ and $\phi_t$ so that the generated frames fit the measurements. It first computes the image-space gradient $A_t^\top(A_t x_t - y_t)$ in `upstream_grads` and then routes it to the state in `downstream_grads`.
- **Hidden step** H (`hidden_step`): advances $h_t$ after the data update without looking at the data, for example one denoising step of a diffusion sampler. It does nothing for a method without a hidden state.
- **Temporal scope**: which frames a map needs to compute frame $t$, declared for each map as `framewise` (frame $t$ only), `windowed` (a few neighboring frames, as for temporal TV or a prior that scores short clips) or `global` (the whole sequence). Attaching a regularizer that couples frames widens the scope automatically. The scope decides how the active set is drawn and how the frames are spread over the GPUs.
- **Active set**: the subset of frames that one iteration updates, of size `active_set_size`. It is the frame analog of a batch in stochastic optimization.
- **Chunk**: a contiguous block of `temporal_chunk_size` frames of the active set that a windowed map evaluates together, extended by `temporal_radius` neighboring frames on either side.
- **Partition**: a contiguous piece of the sequence, of `partition_size` frames, that `run()` solves to the end before it starts the next one.

A partition limits which frames are available, the active set is what one iteration takes from it, and chunks are how a windowed map works through that active set.

This README is intentionally minimal and will be expanded.
