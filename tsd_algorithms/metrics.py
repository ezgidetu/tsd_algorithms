"""Metrics for dynamic reconstructions and their optimized parameters.

dynamic_metrics compares a reconstructed sequence with the ground truth frame
by frame and returns the RMSE, PSNR and SSIM of every frame and their means.
It is the default metric_fn of solver.evaluate(). PSNR and SSIM use one data
range for the whole sequence, the ground truth max minus min, so that frames
are comparable. parameter_metrics compares the optimized parameters, the per
frame φ_t and the shared θ, with their ground truth. Both return plain dicts of
floats and lists.
"""

import numpy as np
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
