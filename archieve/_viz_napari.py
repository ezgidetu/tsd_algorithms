"""View one or more zarr stores in napari, each as its own layer.

    python _viz_napari.py path/to/one.zarr path/to/two.zarr ...

No default path and no default contrast, every zarr store to view must be
given explicitly on the command line.
"""
import argparse
import napari, dask.array as da
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("zarr_paths", nargs="+", type=Path,
                    help="zarr store(s) to view, one layer per store")
args = parser.parse_args()

v = napari.Viewer()
for p in args.zarr_paths:
    v.add_image(da.from_zarr(str(p)), name=p.stem)

v.dims.ndisplay = 3
napari.run()
