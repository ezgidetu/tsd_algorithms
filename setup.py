import os.path

from setuptools import setup

with open(os.path.join(os.path.dirname(__file__), "tsd_algorithms", "VERSION")) as f:
    version = f.read().strip()

setup(
    name="tsd_algorithms",
    version=version,
    description="Dynamic tomography reconstruction algorithms for tomosipo_dynamic",
    # Listed explicitly rather than via find_packages(): the working tree also
    # holds tomosipo_dynamic (its own distribution) and tsd_algorithms.benchmarks
    # (excluded from git), neither of which belongs in this package.
    packages=["tsd_algorithms", "tsd_algorithms.models"],
    package_data={
        # __init__.py reads VERSION at import time, so it must ship.
        "tsd_algorithms": ["VERSION", "configs/*.yaml", "configs/README.md",
                           "models/pretrained/video_model_traced.pt"],
    },
    python_requires=">=3.9",
    install_requires=[
        "tomosipo_dynamic",
        "tomosipo>=0.7.0",
        "torch>=2.0",
        # torch 2.0.1 is built against numpy 1.x. tomosipo 0.7.0 itself supports
        # numpy 2. See environment_minimal.yml.
        "numpy<2",
        "PyYAML",
        "scikit-image",   # psnr/ssim in tsd_algorithms.metrics
    ],
    extras_require={
        # Only for the ImWIP motion model of SAMCIRT in examples/motion_imwip.py,
        # the package itself does not use it.
        "imwip": ["imwip"],
        # tsd_algorithms.viz exports reconstructions for interactive inspection.
        "viz": ["matplotlib", "zarr<3", "dask", "napari"],
    },
)
