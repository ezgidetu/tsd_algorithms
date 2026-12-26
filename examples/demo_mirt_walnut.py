"""SAMCIRT on the moving walnut.

The 20 frames of the data file are projected with 4 parallel beam views each,
spread over one rotation, and Poisson noise is added. SAMCIRT then recovers the
static walnut x_0 and the translation of every frame, once for every case

    no_motion              motion fixed at zero
    learned                motion estimated, no regularizer
    learned_Rphi           smooth motion, first differences
    learned_Rphi_curv      smooth motion, second differences
    learned_Rphi_curv_hi   smooth motion, second differences, stronger
    learned_Rx_lo          spatial TV on the frames, weak
    learned_Rx             spatial TV on the frames
    learned_Rx_hi          spatial TV on the frames, strong
    learned_Rseq           temporal TV on the frames
    gt_motion              motion fixed at the true translations

For every case the script writes to output_mirt_walnut/<case>/

    recon.npy        the reconstructed static walnut
    motion_est.csv   the estimated translations (tz, ty, tx) in voxels
    loss.csv         the loss of every iteration

and summary.csv with the PSNR of x_0, the RMSE of the translations and the
optimization time on all visible GPUs.

    python demo_mirt_walnut.py walnut_motion.h5

make_walnut_motion.py creates the data file from Walnut 1 of the cone beam CT
walnut collection.
"""

import argparse
import csv
import importlib.resources
import time
from pathlib import Path

import numpy as np
import torch

import tomosipo_dynamic as tsd
from motion_grid import TranslationMotionOperator
from tsd_algorithms.datasets import walnut_motion
from tsd_algorithms.metrics import psnr, rmse
from tsd_algorithms.mirt import MIRTAlgorithm, load_config, mirt
from tsd_algorithms.regularizer import SmoothSpatialTV, SmoothTemporalTV, VariantSmoothDiff

BIN_SIZE = 4                 # views per frame
DET_SHAPE = (972, 768)
PHOTONS = 3.0e3              # incident photon count of the Poisson noise
MU_MAX = 4.0                 # peak optical depth of the noise model

CASES = {
    "no_motion":            dict(lr_var=0.0),
    "learned":              dict(),
    "learned_Rphi":         dict(variant_regularizer=VariantSmoothDiff(lam=500.0)),
    "learned_Rphi_curv":    dict(variant_regularizer=VariantSmoothDiff(lam=500.0, order=2)),
    "learned_Rphi_curv_hi": dict(variant_regularizer=VariantSmoothDiff(lam=2000.0, order=2)),
    "learned_Rx_lo":        dict(spatial_regularizer=SmoothSpatialTV(lam=3e-2)),
    "learned_Rx":           dict(spatial_regularizer=SmoothSpatialTV(lam=1e-1)),
    "learned_Rx_hi":        dict(spatial_regularizer=SmoothSpatialTV(lam=3e-1)),
    "learned_Rseq":         dict(temporal_regularizer=SmoothTemporalTV(lam=1e-1),
                                 temporal_chunk_size=2),   # two frames at a time fit an 8 GB GPU
    "gt_motion":            dict(lr_var=0.0),
}


def add_poisson_noise(y, photons, mu_max):
    """Poisson noise in the transmission domain, returned on the scale of y."""
    s = mu_max / y.max().clamp_min(1e-8)
    counts = torch.poisson(photons * torch.exp(-(y * s))).clamp_min(1.0)
    return -torch.log(counts / photons) / s


def operator(x, devices):
    """BIN_SIZE parallel beam views per frame of x, over one rotation."""
    n_views = x.geometry.num_bins * BIN_SIZE
    sg = tsd.scan(num_views=n_views, angular_increment=2 * np.pi / n_views,
                  is_rotational=True, pg_type="parallel", det_shape=DET_SHAPE)
    sg.rebin(bin_size=BIN_SIZE)
    return tsd.dynamicoperator(x.geometry, sg, devices=devices)


def run(name, A, y, reference, translations, devices, n_iter, out_dir):
    config = load_config(str(importlib.resources.files("tsd_algorithms") / "configs" / "mirt.yaml"))
    for key, value in CASES[name].items():
        setattr(config, key, value)
    if n_iter is not None:
        config.n_iter = n_iter
    config.device = torch.device(f"cuda:{devices[0]}")
    config.motion = TranslationMotionOperator(reference.shape)

    solver = MIRTAlgorithm(A, y, config)
    if name == "gt_motion":
        solver.set_time_variant_params_flat(torch.from_numpy(translations).flatten())
    t0 = time.perf_counter()
    mirt(A, y, config=config, solver=solver)
    t_opt = time.perf_counter() - t0
    x0, p = (v.detach().cpu().numpy() for v in solver.get_opt_vars())
    solver.close()   # stop the workers, so the next case starts its own

    d = out_dir / name
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "recon.npy", x0)
    np.savetxt(d / "motion_est.csv", p, delimiter=",", header="tz,ty,tx", comments="")
    np.savetxt(d / "loss.csv", solver.loss_history)
    n = len(solver.loss_history)
    return dict(case=name, n_gpu=len(devices), n_iter=n,
                psnr=psnr(x0, reference, data_range=float(reference.max())),
                motion_rmse=rmse(p, translations), t_opt=t_opt, s_per_iter=t_opt / max(n, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", help="path to walnut_motion.h5")
    parser.add_argument("--cases", nargs="+", default=list(CASES), choices=list(CASES))
    parser.add_argument("--n-iter", type=int, default=None, help="default from mirt.yaml")
    parser.add_argument("--out", type=Path, default=Path("output_mirt_walnut"))
    args = parser.parse_args()

    devices = list(range(torch.cuda.device_count()))
    if not devices:
        raise SystemExit("This demo needs at least one CUDA GPU.")
    torch.manual_seed(0)   # the same noise every run
    x, reference, translations = walnut_motion(args.data)
    A = operator(x, devices)
    y = add_poisson_noise(A(x).materialize(), PHOTONS, MU_MAX).contiguous().pin_memory()

    args.out.mkdir(parents=True, exist_ok=True)
    np.savetxt(args.out / "motion_true.csv", translations, delimiter=",", header="tz,ty,tx",
               comments="")
    rows = []
    for name in args.cases:
        r = run(name, A, y, reference, translations, devices, args.n_iter, args.out)
        rows.append(r)
        print(f"{name:21s} PSNR {r['psnr']:.2f} dB  motion RMSE {r['motion_rmse']:.3f}  "
              f"{r['t_opt']:.0f} s on {r['n_gpu']} GPU", flush=True)

    with open(args.out / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
