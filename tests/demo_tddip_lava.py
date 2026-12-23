"""TD-DIP on the LavaLamp data.

The 360 views of the data file are reconstructed once for every bin size
b = 1, 5, 20, 60, 180, which gives T = 360, 72, 18, 6, 2 frames. One view per
bin is held out of the fit, so each frame is fitted to b - 1 views and then
checked on a view it has not seen. With b = 1 nothing can be held out.

For every bin size the script writes to output_tddip_lava/bin{b:03d}/

    recon_frame{t}.npy     the frame that contains 9.16 s, at 256^3
    movie.zarr             all frames, at 128^3
    data_consistency.csv   per frame ||A_t x_t - y_t|| / ||y_t|| on the fitted views
    heldout_error.csv      the same on the held out view

and summary.csv with the mean residuals.

    python demo_tddip_lava.py lavalamp_views14110-14469.h5

The data file is part of the LavaLamp dataset on Zenodo, DOI TODO.
"""

import argparse
import csv
import importlib.resources
from pathlib import Path

import numpy as np
import torch

import tomosipo_dynamic as tsd
from tsd_algorithms.datasets import lavalamp
from tsd_algorithms.tddip import load_config, tddip
from tsd_algorithms.viz import to_zarr

BIN_SIZES = [1, 5, 20, 60, 180]
RECON_SHAPE = (256, 256, 256)
TARGET_VIEW = 229   # 9.16 s into the window, saved at full resolution


def split_views(n_views, b):
    """Hold out the last view of every bin. Returns the fitted and the held out views."""
    if b == 1:
        return np.arange(n_views), np.arange(0)
    heldout = np.arange(b - 1, n_views, b)
    return np.setdiff1d(np.arange(n_views), heldout), heldout


def operator(path, views, bin_size, devices):
    """The operator over the given views in bins of bin_size, and their measurements."""
    y, size = lavalamp(path, views=views)
    y.geometry.rebin(bin_size)
    vg = tsd.time_stacked_volume(num_bins=y.geometry.num_bins, shape=RECON_SHAPE, size=size)
    return tsd.dynamicoperator(vg, y.geometry, devices=devices), y


def residuals(A, x, y):
    """||A_t x_t - y_t|| / ||y_t|| for every frame."""
    out = []
    for t in range(A.num_bins):
        Ax = A[t](x[t].to(A.device_for(t)))
        y_t = y[t].to(Ax.device)
        out.append((torch.linalg.norm(Ax - y_t) / torch.linalg.norm(y_t)).item())
    return np.array(out)


def run(path, b, n_iter, devices, target_time, out_dir):
    fit, heldout = split_views(360, b)
    A, y = operator(path, fit, max(b - 1, 1), devices)

    # A decoder that fits a 256^3 frame on one 11 GB GPU.
    config = load_config(str(importlib.resources.files("tsd_algorithms") / "configs" / "tddip3d.yaml"))
    config.target_shape = list(RECON_SHAPE)
    config.ndf, config.style_size, config.up_factor = 4, 8, 32
    config.n_iter = n_iter
    config.active_set_size = A.num_bins   # with a shuffled sweep, every step uses all frames
    config.frame_sampling = "shuffled"
    config.device = torch.device(f"cuda:{devices[0]}")

    (x, _), solver = tddip(A, y, config=config)
    solver.close()   # stop the workers, so the next bin size starts its own

    d = out_dir / f"bin{b:03d}"
    d.mkdir(parents=True, exist_ok=True)
    fitted = residuals(A, x, y)
    np.savetxt(d / "data_consistency.csv", fitted)
    held = np.array([np.nan])
    if b > 1:
        A_held, y_held = operator(path, heldout, 1, devices)
        held = residuals(A_held, x, y_held)
        np.savetxt(d / "heldout_error.csv", held)
    t = y.geometry.time_to_index(target_time)
    np.save(d / f"recon_frame{t}.npy", x[t].detach().cpu().numpy())
    to_zarr(x, d / "movie.zarr", downsample=2)
    return dict(b=b, T=A.num_bins, target_frame=t, fitted=fitted.mean(), heldout=held.mean(),
                final_loss=solver.loss_history[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", help="path to lavalamp_views14110-14469.h5")
    parser.add_argument("--bins", type=int, nargs="+", default=BIN_SIZES, choices=BIN_SIZES)
    parser.add_argument("--n-iter", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=Path("output_tddip_lava"))
    args = parser.parse_args()

    devices = list(range(torch.cuda.device_count()))
    if not devices:
        raise SystemExit("This demo needs at least one CUDA GPU.")
    y, _ = lavalamp(args.data)
    target_time = float(y.geometry.timestamps[TARGET_VIEW])

    rows = []
    for b in args.bins:
        r = run(args.data, b, args.n_iter, devices, target_time, args.out)
        rows.append(r)
        print(f"b={b:3d}  T={r['T']:3d}  fitted {r['fitted']:.3f}  held out {r['heldout']:.3f}",
              flush=True)

    with open(args.out / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
