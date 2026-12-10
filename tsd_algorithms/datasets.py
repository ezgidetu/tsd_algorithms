from pathlib import Path

import h5py
import tifffile
import tomosipo_dynamic as tsd
import torch


def lavalamp(path):
    """Load the LavaLamp views as a cone beam ScanGeometry and its view stream.

    The views keep their acquisition order, calibrated geometry and
    acquisition times, so ``sg.rebin`` sets the frames and ``y`` follows.
    Lengths are in units of 0.5 mm voxels.
    """
    with h5py.File(path, "r") as f:
        views = f["projections"][()]
        sg = tsd.scan_vec(pg_type="cone", det_shape=views.shape[1:],
                          pg_vectors=f["vectors"][()], timestamps=f["time_s"][()])
    return sg, tsd.dynamic_data(sg, torch.from_numpy(views.transpose(1, 0, 2).copy()))


def walnut(path):
    """Load the full_AGD_50 reconstruction of one walnut of the cone beam CT
    walnut collection, path being its folder such as Walnut1.
    """
    return tifffile.imread(sorted(Path(path).glob("Reconstructions/full_AGD_50_*.tiff")))
