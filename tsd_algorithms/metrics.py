"""Metrics for dynamic reconstructions and their optimized parameters.

dynamic_metrics compares a reconstructed sequence with the ground truth frame
by frame and returns the RMSE, PSNR and SSIM of every frame and their means.
It is the default metric_fn of solver.evaluate(). PSNR and SSIM use one data
range for the whole sequence, the ground truth max minus min, so that frames
are comparable. parameter_metrics compares the optimized parameters, the per
frame φ_t and the shared θ, with their ground truth. Both return plain dicts of
floats and lists.

Without a ground truth, a reconstruction can be checked on measured views that
were left out of the fit. heldout_split chooses them, relative_residuals
compares the frames with the measurements, and heldout_curve follows a solver
over its iterations and suggests how many to run.
"""

import numpy as np
import torch
from skimage.metrics import structural_similarity


def _to_numpy(x):
    if hasattr(x, "detach"):              # torch tensor (possibly on GPU)
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _data_range(ref):
    ref = _to_numpy(ref)
    return float(ref.max() - ref.min())


def _psnr_from_rmse(err, data_range):
    if err == 0.0:
        return float("inf")
    return float(20.0 * np.log10(data_range / err))


def rmse(x, ref):
    x = _to_numpy(x).astype(np.float64, copy=False)
    ref = _to_numpy(ref).astype(np.float64, copy=False)
    return float(np.sqrt(np.mean((x - ref) ** 2)))


def psnr(x, ref, data_range=None):
    if data_range is None:
        data_range = _data_range(ref)
    return _psnr_from_rmse(rmse(x, ref), data_range)


def ssim(x, ref, data_range=None):
    x, ref = _to_numpy(x), _to_numpy(ref)
    if data_range is None:
        data_range = _data_range(ref)
    return float(structural_similarity(ref, x, data_range=data_range))


def _gt_data_range(x_gt, T):
    lo, hi = np.inf, -np.inf
    for t in range(T):
        g = _to_numpy(x_gt[t])
        lo, hi = min(lo, float(g.min())), max(hi, float(g.max()))
    return hi - lo


def dynamic_metrics(recon, x_gt, T=None, algo=None, data_range=None):
    """Per frame RMSE, PSNR and SSIM of recon against x_gt, and their means.

    recon and x_gt are indexable per frame, stacked (T, *vol) tensors or
    arrays, or DynamicData. evaluate() also passes the solver as algo, so that
    a custom metric_fn can use it. This one does not.
    """
    T = int(T) if T is not None else len(x_gt)
    if data_range is None:
        data_range = _gt_data_range(x_gt, T)

    out = {"data_range": float(data_range), "rmse": [], "psnr": [], "ssim": []}
    for t in range(T):
        g = _to_numpy(x_gt[t]).astype(np.float64)
        r = _to_numpy(recon[t]).astype(np.float64)
        err = rmse(r, g)
        out["rmse"].append(err)
        out["psnr"].append(_psnr_from_rmse(err, data_range))
        out["ssim"].append(ssim(r, g, data_range))

    for key in ("rmse", "psnr", "ssim"):
        out[f"{key}_mean"] = float(np.mean(out[key]))
    return out


def parameter_metrics(algo, phi_gt=None, theta_gt=None):
    """Error of the final optimized parameters against ground truth.

    phi_gt:   per-frame ground truth, indexable as phi_gt[t] matching
              optimizer.time_variant_params[t][0] (e.g. (T, n_motion) motion
              parameters for MIRT/SAMCIRT).
    theta_gt: ground truth for the shared parameter
              optimizer.time_invariant_params[0] (e.g. the reference volume).
    """
    opt = algo._optimizer
    out = {}

    if phi_gt is not None:
        errs, max_abs = [], 0.0
        for t in range(algo.T):
            p = _to_numpy(opt.time_variant_params[t][0]).astype(np.float64)
            g = _to_numpy(phi_gt[t]).astype(np.float64)
            errs.append(float(np.sqrt(np.mean((p - g) ** 2))))
            max_abs = max(max_abs, float(np.max(np.abs(p - g))))
        out["phi_rmse"] = errs
        out["phi_rmse_mean"] = float(np.mean(errs))
        out["phi_max_abs_err"] = max_abs

    if theta_gt is not None:
        theta = opt.time_invariant_params[0]
        out["theta_rmse"] = rmse(theta, theta_gt)
        out["theta_psnr"] = psnr(theta, theta_gt)

    return out


def heldout_split(n_views, bin_size, interleaved=False):
    """Hold out one view of every bin. Returns the positions of the fitted and
    of the held out views in the acquisition.

    Rebin the fitted views to bin_size - 1 with the same interleaved setting,
    and leave the held out views at one view per bin. Held out view t then
    belongs to frame t. With bin_size 1 there is no view to spare, and nothing
    is held out.
    """
    if n_views % bin_size:
        raise ValueError(f"{n_views} views do not split evenly into bins of {bin_size}.")
    views = np.arange(n_views)
    if bin_size == 1:
        return views, views[:0]
    n_bins = n_views // bin_size
    heldout = views[-n_bins:] if interleaved else views[bin_size - 1::bin_size]
    return np.setdiff1d(views, heldout), heldout


def relative_residuals(A, x, y):
    """||A_t x_t - y_t|| / ||y_t|| of every frame, as an array of length T.

    x and y are indexable per frame, stacked tensors or arrays, or DynamicData.
    """
    out = []
    with torch.no_grad():
        for t in range(A.num_bins):
            device = A.device_for(t)
            y_t = torch.as_tensor(y[t]).to(device)
            Ax_t = A[t](torch.as_tensor(x[t]).to(device))
            out.append((torch.linalg.norm(Ax_t - y_t) / torch.linalg.norm(y_t)).item())
    return np.array(out)


def heldout_curve(solver, A_heldout, y_heldout, n_iter, every):
    """Run a fresh solver for n_iter steps and record the mean relative residual
    on the fitted and the held out views every `every` steps.

    Returns both curves and best_iteration, the step with the lowest held out
    residual. Not for diffusion samplers, their schedule fixes the steps.
    """
    out = {"iterations": [], "fitted": [], "heldout": []}
    done = 0
    while done < n_iter:
        steps = min(every, n_iter - done)
        x, _ = solver.run(steps)
        done += steps
        out["iterations"].append(done)
        out["fitted"].append(float(relative_residuals(solver._A, x, solver._y).mean()))
        out["heldout"].append(float(relative_residuals(A_heldout, x, y_heldout).mean()))
    out["best_iteration"] = out["iterations"][int(np.argmin(out["heldout"]))]
    return out
