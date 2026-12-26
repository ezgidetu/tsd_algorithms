"""DDS with a video diffusion prior on the breathing Shepp-Logan phantom.

The 32 frames of the data file are projected with P parallel beam views each,
for P = 4, 8, 16, 32. The views of all frames together cover half a rotation,
interleaved so that the P views of a frame are P distinct directions. Every P
is reconstructed twice, with the trained video prior and with the prior turned
off (eps = 0), which leaves the data consistency steps of the same sampler.

For every case the script writes to output_dds_video_breathing/P{P:03d}_{prior,noprior}/

    recon.npy     the reconstructed frames, (32, 256, 256)
    psnr.csv      the PSNR of every frame

and summary.csv with the mean PSNR and the correlation r between the time
varying parts of the reconstruction and of the ground truth, the frames minus
their temporal mean. The video prior ships with tsd_algorithms. The 32 frames
are one clip of the prior, so the reconstruction runs on the first GPU.

    python demo_dds_video_breathing.py

The data file data/breathing_phantom.h5 holds a simulated movie, the
Shepp-Logan phantom scaled isotropically over one breathing cycle, by up to
15 percent.
"""

import argparse
import csv
import importlib.resources
from pathlib import Path

import numpy as np
import torch

import tomosipo_dynamic as tsd
from tsd_algorithms.datasets import breathing_phantom
from tsd_algorithms.dds_video import dds_video, load_config
from tsd_algorithms.metrics import psnr

VIEWS_PER_FRAME = [32, 16, 8, 4]
DET_SHAPE = (1, 363)
MODEL = importlib.resources.files("tsd_algorithms") / "models" / "pretrained" / "video_model_traced.pt"


def operator(x, P, device):
    """P parallel beam views per frame of x, interleaved over half a rotation."""
    n_views = x.geometry.num_bins * P
    sg = tsd.scan(num_views=n_views, angular_increment=np.pi / n_views,
                  is_rotational=True, pg_type="parallel", det_shape=DET_SHAPE)
    sg.rebin(bin_size=P, interleaved=True)
    return tsd.dynamicoperator(x.geometry, sg, devices=[device])


def dynamic_correlation(a, b):
    """Correlation of a and b after removing their temporal mean."""
    da = (a - a.mean(0, keepdims=True)).ravel()
    db = (b - b.mean(0, keepdims=True)).ravel()
    return float(np.corrcoef(da, db)[0, 1])


def run(x, gt, P, prior, device, out_dir):
    A = operator(x, P, device)
    y = A(x).materialize(device="cpu")

    config = load_config(str(importlib.resources.files("tsd_algorithms") / "configs" / "dds_video.yaml"))
    config.model.ckpt_load_name = str(MODEL) if prior else None
    config.device = torch.device(f"cuda:{device}")
    recon, _, _ = dds_video(A, y, config=config)
    recon = np.asarray(recon.materialize())[:, 0]   # (T, H, W)

    d = out_dir / f"P{P:03d}_{'prior' if prior else 'noprior'}"
    d.mkdir(parents=True, exist_ok=True)
    frame_psnr = np.array([psnr(recon[t], gt[t]) for t in range(len(gt))])
    np.save(d / "recon.npy", recon)
    np.savetxt(d / "psnr.csv", frame_psnr)
    return dict(P=P, prior=prior, mean_psnr=frame_psnr.mean(), r=dynamic_correlation(recon, gt))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path,
                        default=Path(__file__).resolve().parent / "data" / "breathing_phantom.h5")
    parser.add_argument("--views", type=int, nargs="+", default=VIEWS_PER_FRAME,
                        choices=VIEWS_PER_FRAME, help="views per frame P")
    parser.add_argument("--out", type=Path, default=Path("output_dds_video_breathing"))
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("This demo needs a CUDA GPU.")
    x = breathing_phantom(args.data)
    gt = np.stack([np.asarray(x[t])[0] for t in range(x.geometry.num_bins)])

    rows = []
    for P in args.views:
        for prior in (True, False):
            r = run(x, gt, P, prior, 0, args.out)
            rows.append(r)
            print(f"P={P:2d}  {'prior   ' if prior else 'no prior'}  PSNR {r['mean_psnr']:.2f} dB  "
                  f"r {r['r']:.2f}", flush=True)

    with open(args.out / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
