"""Evaluation metrics for dynamic reconstructions and optimized parameters.

Two entry points, both returning plain dicts of floats / per-frame lists
(JSON- and CSV-friendly):

  dynamic_metrics    — image-space quality of the reconstructed sequence
                       (per-frame PSNR / RMSE / SSIM + means).  Matches the
                       metric_fn signature used by solver.evaluate(), so it
                       drops straight into a config:

                           cfg.metric_fn = dynamic_metrics
                           recon, m = solver.evaluate(x_gt, metric_fn=dynamic_metrics)

  parameter_metrics  — error of the final optimized parameters against
                       ground truth: per-frame φ_t (e.g. motion parameters)
                       and/or the shared θ (e.g. reference volume).

PSNR uses one data range for the whole sequence (gt max − min) so frames are
comparable; SSIM (soft dependency: scikit-image) uses the same range.
"""

import numpy as np


def _to_numpy(x):
    if hasattr(x, "detach"):              # torch tensor (possibly on GPU)
        return x.detach().cpu().numpy()
    return np.asarray(x)


def rmse(x, ref):
    x, ref = _to_numpy(x).astype(np.float64), _to_numpy(ref).astype(np.float64)
    return float(np.sqrt(np.mean((x - ref) ** 2)))


def psnr(x, ref, data_range=None):
    if data_range is None:
        ref_np = _to_numpy(ref)
        data_range = float(ref_np.max() - ref_np.min())
    err = rmse(x, ref)
    if err == 0.0:
        return float("inf")
    return float(20.0 * np.log10(data_range / err))


def ssim(x, ref, data_range=None):
    try:
        from skimage.metrics import structural_similarity
    except ImportError:
        raise ImportError("ssim needs scikit-image: pip install scikit-image")
    x, ref = _to_numpy(x), _to_numpy(ref)
    if data_range is None:
        data_range = float(ref.max() - ref.min())
    return float(structural_similarity(ref, x, data_range=data_range))


def _gt_data_range(x_gt, T):
    lo, hi = np.inf, -np.inf
    for t in range(T):
        g = _to_numpy(x_gt[t])
        lo, hi = min(lo, float(g.min())), max(hi, float(g.max()))
    return hi - lo


def dynamic_metrics(recon, x_gt, T=None, algo=None, data_range=None):
    """Per-frame PSNR / RMSE / SSIM of the sequence + their means.

    recon, x_gt: anything indexable per frame — stacked (T, *vol)
    tensors/arrays or lazy DynamicData.  SSIM is skipped (with a None entry)
    when scikit-image is not installed.
    """
    del algo
    T = int(T) if T is not None else len(x_gt)
    if data_range is None:
        data_range = _gt_data_range(x_gt, T)

    try:
        from skimage.metrics import structural_similarity
    except ImportError:
        structural_similarity = None

    out = {"data_range": float(data_range),
           "rmse": [], "psnr": [],
           "ssim": [] if structural_similarity is not None else None}
    for t in range(T):
        g = _to_numpy(x_gt[t]).astype(np.float64)
        r = _to_numpy(recon[t]).astype(np.float64)
        e = float(np.sqrt(np.mean((r - g) ** 2)))
        out["rmse"].append(e)
        out["psnr"].append(float("inf") if e == 0.0
                           else float(20.0 * np.log10(data_range / e)))
        if structural_similarity is not None:
            out["ssim"].append(float(structural_similarity(
                g, r, data_range=data_range)))

    for key in ("rmse", "psnr", "ssim"):
        if out[key] is not None:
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
