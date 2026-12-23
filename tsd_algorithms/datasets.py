from pathlib import Path

import h5py
import numpy as np
import tifffile
import tomosipo_dynamic as tsd
import torch


def lavalamp(path, views=None):
    """Load views of the LavaLamp scan as a view stream over their cone beam
    ScanGeometry.

    views selects views of the file by position, all by default. Each view
    keeps its calibrated geometry and acquisition time, so rebinning
    y.geometry sets the frames and y follows. Also returns the size (z, y, x)
    of the volume the geometry is calibrated for, to pass as size to the
    volume geometry.
    """
    idx = slice(None) if views is None else np.asarray(views)
    with h5py.File(path, "r") as f:
        projections = f["projections"][()][idx]
        sg = tsd.scan_vec(pg_type="cone", det_shape=projections.shape[1:],
                          pg_vectors=f["vectors"][()][idx], timestamps=f["time_s"][()][idx])
        size = tuple(float(s) for s in f.attrs["volume_shape_zyx"])
    return tsd.dynamic_data(sg, torch.from_numpy(projections.transpose(1, 0, 2).copy())), size


def walnut(path):
    """Load the full_AGD_50 reconstruction of one walnut of the cone beam CT
    walnut collection, path being its folder such as Walnut1.
    """
    return tifffile.imread(sorted(Path(path).glob("Reconstructions/full_AGD_50_*.tiff")))
