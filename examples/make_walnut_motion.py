"""Create the moving walnut that demo_mirt_walnut.py reconstructs.

The static walnut is the full_AGD_50 reconstruction of Walnut 1 from the cone
beam CT walnut collection, H. Der Sarkissian et al., A cone-beam X-ray computed
tomography data collection designed for machine learning, Scientific Data 6,
215 (2019), https://doi.org/10.5281/zenodo.2686726. It is translated rigidly
over 20 frames with the warping operators of ImWIP, J. Renders et al., ImWIP:
Open-source image warping toolbox with adjoints and derivatives, SoftwareX 24,
101524 (2023). Along x the walnut drifts from +10 to -10 voxels, along y it
stays in place, and along z it oscillates with an amplitude of 2 voxels and
5 periods.

The script writes walnut_motion.h5 with

    movie          the frames, (20, 501, 501, 501)
    reference      the static walnut
    translations   the translation of every frame in voxels, (tz, ty, tx)

    python make_walnut_motion.py path/to/Walnut1

ImWIP needs a CUDA GPU, pip install git+https://github.com/RendersJens/ImWIP.git
"""

import argparse
from pathlib import Path

import h5py
import imwip
import numpy as np

from tsd_algorithms.datasets import walnut

T = 20


def translations(T):
    """(T, 3) translations in voxels, ordered (z, y, x)."""
    s = np.linspace(0.0, 1.0, T)
    tz = 2.0 * np.sin(2.0 * np.pi * (T / 4) * s)
    tx = 10.0 * (1.0 - 2.0 * s)
    return np.stack([tz, np.zeros(T), tx], axis=1).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("walnut", help="path to the Walnut1 folder of the walnut collection")
    parser.add_argument("--out", type=Path, default=Path("walnut_motion.h5"))
    args = parser.parse_args()

    reference = walnut(args.walnut).astype(np.float32)
    p = translations(T)
    with h5py.File(args.out, "w") as f:
        f.attrs["description"] = ("One walnut translated rigidly over 20 frames. movie holds the "
                                  "frames, reference the static walnut and translations the shift "
                                  "of every frame in voxels, ordered (z, y, x).")
        f.create_dataset("reference", data=reference)
        f.create_dataset("translations", data=p)
        movie = f.create_dataset("movie", shape=(T, *reference.shape), dtype="float32",
                                 chunks=(1, *reference.shape))
        for t in range(T):
            warp = imwip.AffineWarpingOperator3D(im_shape=reference.shape, translation=tuple(p[t]),
                                                 adjoint_type="inverse", indexing="ij", backend="cpp")
            movie[t] = np.asarray(warp @ reference.ravel(), dtype=np.float32).reshape(reference.shape)
            print(f"frame {t + 1}/{T}", flush=True)


if __name__ == "__main__":
    main()
