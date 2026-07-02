"""Explicit regularizers for the TSD objective.

The regularized objective is

    L_reg := (1/2) ||A X - Y||^2 + R_X(X) + R_Phi(Phi) + R_theta(theta),

where
  R_X(X)       acts in image space; may be frame-decomposable
               R_X(X) = sum_t R_x(x_t) or coupled across the sequence
               (e.g. temporal total-variation).
  R_Phi(Phi)   acts on the time-variant parameters Phi = {phi_t}.
  R_theta(theta) acts on the time-invariant parameters theta.

Gradients from R_X augment the upstream image-space gradient before
downstream routing.  Gradients from R_Phi and R_theta are added directly
to the corresponding parameter update inside data_consistency_map.
"""

import numpy as np
import torch


def _is_tensor(x):
    return isinstance(x, torch.Tensor)


def _zeros_like(x):
    return torch.zeros_like(x) if _is_tensor(x) else np.zeros_like(x)


def _to_float(x):
    if _is_tensor(x):
        return float(x.detach().cpu().item())
    return float(x)


def _match_type(x, like):
    if _is_tensor(x) and _is_tensor(like):
        return x.to(device=like.device, dtype=like.dtype, non_blocking=True)
    return x


def _smooth_norm(diff, eps):
    """h(diff) = sum sqrt(diff^2 + eps^2)."""
    if _is_tensor(diff):
        return torch.sqrt(diff * diff + eps * eps).sum()
    return np.sqrt(diff * diff + eps * eps).sum()


def _smooth_norm_grad(diff, eps):
    """Gradient of h(diff) = sum sqrt(diff^2 + eps^2)."""
    if _is_tensor(diff):
        return diff / torch.sqrt(diff * diff + eps * eps)
    return diff / np.sqrt(diff * diff + eps * eps)


def _forward_diff(x, dim):
    lo = [slice(None)] * x.ndim
    hi = [slice(None)] * x.ndim
    lo[dim] = slice(0, -1)
    hi[dim] = slice(1, None)
    return x[tuple(hi)] - x[tuple(lo)]


def _add_forward_diff_adjoint_(grad, edge_grad, dim):
    """Add D^T edge_grad for D x = x[i+1] - x[i]."""
    lo = [slice(None)] * grad.ndim
    hi = [slice(None)] * grad.ndim
    lo[dim] = slice(0, -1)
    hi[dim] = slice(1, None)
    grad[tuple(lo)] -= edge_grad
    grad[tuple(hi)] += edge_grad


def _spatial_dim(x, axis_name):
    """Map x/y/z notation to the last spatial dimensions of x."""
    if axis_name == "x":
        return x.ndim - 1
    if axis_name == "y" and x.ndim >= 2:
        return x.ndim - 2
    if axis_name == "z" and x.ndim >= 3:
        return x.ndim - 3
    return None


def _variant_param(algo, t, like=None):
    if t < 0 or t >= getattr(algo, "T", 0):
        return None

    optimizer = getattr(algo, "_optimizer", None)
    if optimizer is None or t >= len(optimizer.time_variant_params):
        return None

    params_t = optimizer.time_variant_params[t]
    if not params_t:
        return None

    phi_t = params_t[0]
    return _match_type(phi_t, like) if like is not None else phi_t


# ---------------------------------------------------------------------------
# Base interfaces
# ---------------------------------------------------------------------------


class TSDPrior:
    """Marker root for all explicit regularizers."""
    pass


class ImageSpacePrior(TSDPrior):
    """R_X: acts on frame estimates x_t. Default returns zero."""

    # Temporal scope of grad_x_t (Table 1, CLAUDE.tex).  The algorithm widens
    # Γ's scope to this at init, so e.g. a temporal TV automatically makes
    # the data-consistency map 'windowed'.
    temporal_scope = 'frame-wise'

    def grad_x_t(self, x_t, t, algo):
        del x_t, t, algo
        return 0.0

    def loss_x_t(self, x_t, t, algo):
        del x_t, t, algo
        return 0.0


class SpatialPrior(ImageSpacePrior):
    """R_x: frame-decomposable, acts independently on each x_t."""
    pass


class TemporalPrior(ImageSpacePrior):
    """R_seq: couples neighboring frames x_t."""
    temporal_scope = 'windowed'


class VariantParamPrior(TSDPrior):
    """R_Phi: acts on time-variant parameters phi_t."""

    def grad_phi_t(self, phi_t, t, algo):
        del phi_t, t, algo
        return 0.0

    def loss_phi_t(self, phi_t, t, algo):
        del phi_t, t, algo
        return 0.0


class InvariantParamPrior(TSDPrior):
    """R_theta: acts on time-invariant parameters theta."""

    def grad_theta(self, theta, algo):
        del theta, algo
        return 0.0

    def loss_theta(self, theta, algo):
        del theta, algo
        return 0.0


ZeroPrior = ImageSpacePrior  # no-op R_X term


# ---------------------------------------------------------------------------
# R_x and R_seq
# ---------------------------------------------------------------------------


class SmoothSpatialTV(SpatialPrior):
    """R_x(x_t) = lam * sum_axis h(D_axis x_t)."""

    def __init__(self, lam=1.0, eps=1e-3, axes="xyz"):
        self.lam = float(lam)
        self.eps = float(eps)
        self.axes = "".join(dict.fromkeys(axes.lower()))

    def _dims(self, x_t):
        dims = []
        for name in self.axes:
            dim = _spatial_dim(x_t, name)
            if dim is not None and dim not in dims:
                dims.append(dim)
        return dims

    def grad_x_t(self, x_t, t, algo):
        del t, algo
        if self.lam == 0.0:
            return 0.0

        grad = _zeros_like(x_t)
        for dim in self._dims(x_t):
            diff = _forward_diff(x_t, dim)
            edge_grad = _smooth_norm_grad(diff, self.eps)
            _add_forward_diff_adjoint_(grad, edge_grad, dim)
        return self.lam * grad

    def loss_x_t(self, x_t, t, algo):
        del t, algo
        value = 0.0
        for dim in self._dims(x_t):
            value = value + _smooth_norm(_forward_diff(x_t, dim), self.eps)
        return self.lam * _to_float(value)


class SmoothTemporalTV(TemporalPrior):
    """R_seq(x) = lam * sum_{t=1}^{T-1} h(x_t - x_{t-1})."""

    def __init__(self, lam=1.0, eps=1e-3):
        self.lam = float(lam)
        self.eps = float(eps)

    def _cached_x(self, algo, t, like):
        x_cache = getattr(algo, "_x_cache", {})
        if t not in x_cache:
            return None
        return _match_type(x_cache[t], like)

    def grad_x_t(self, x_t, t, algo):
        if self.lam == 0.0:
            return 0.0

        grad = 0.0
        x_prev = self._cached_x(algo, t - 1, x_t)
        if x_prev is not None:
            grad = grad + _smooth_norm_grad(x_t - x_prev, self.eps)

        x_next = self._cached_x(algo, t + 1, x_t)
        if x_next is not None:
            grad = grad - _smooth_norm_grad(x_next - x_t, self.eps)

        return self.lam * grad

    def loss_x_t(self, x_t, t, algo):
        x_next = self._cached_x(algo, t + 1, x_t)
        if x_next is None:
            return 0.0
        return self.lam * _to_float(_smooth_norm(x_next - x_t, self.eps))


# ---------------------------------------------------------------------------
# R_Phi and R_theta
# ---------------------------------------------------------------------------


class SmoothTemporalPrior(VariantParamPrior):
    """R_Phi(Phi) = lam * sum_{t=1}^{T-1} h(phi_t - phi_{t-1}).

    This is a generic explicit temporal regularizer for any single
    tensor-valued phi_t stored in ``optimizer.time_variant_params[t][0]``.
    """

    def __init__(self, lam=1.0, eps=1e-3):
        self.lam = float(lam)
        self.eps = float(eps)

    def grad_phi_t(self, phi_t, t, algo):
        if self.lam == 0.0:
            return 0.0

        grad = 0.0
        phi_prev = _variant_param(algo, t - 1, like=phi_t)
        if phi_prev is not None:
            grad = grad + _smooth_norm_grad(phi_t - phi_prev, self.eps)

        phi_next = _variant_param(algo, t + 1, like=phi_t)
        if phi_next is not None:
            grad = grad - _smooth_norm_grad(phi_next - phi_t, self.eps)

        return self.lam * grad

    def loss_phi_t(self, phi_t, t, algo):
        phi_next = _variant_param(algo, t + 1, like=phi_t)
        if phi_next is None:
            return 0.0
        return self.lam * _to_float(_smooth_norm(phi_next - phi_t, self.eps))


def _second_diff(algo, k, like):
    """Central second difference phi_{k+1} - 2 phi_k + phi_{k-1}, or None when
    either neighbour of k is out of range."""
    phi_prev = _variant_param(algo, k - 1, like=like)
    phi_k    = _variant_param(algo, k,     like=like)
    phi_next = _variant_param(algo, k + 1, like=like)
    if phi_prev is None or phi_k is None or phi_next is None:
        return None
    return phi_next - 2.0 * phi_k + phi_prev


class SmoothCurvatureTemporalPrior(VariantParamPrior):
    """Second-difference R_Phi(Phi) = lam * sum_t h(phi_{t+1} - 2 phi_t + phi_{t-1}).

    Penalizes the *curvature* (acceleration) of the motion trajectory rather
    than its velocity, so a constant-velocity ramp is left unpenalized and only
    jitter/curvature is smoothed.  This is the natural prior for a smooth
    trajectory (linear sweep + gentle oscillation) that the first-difference
    SmoothTemporalPrior would otherwise bias toward constant motion.
    """

    def __init__(self, lam=1.0, eps=1e-3):
        self.lam = float(lam)
        self.eps = float(eps)

    def grad_phi_t(self, phi_t, t, algo):
        if self.lam == 0.0:
            return 0.0
        # phi_t enters the curvature terms centered at t-1, t, t+1 with weights
        # +1, -2, +1 (the D^T D stencil of the second-difference operator).
        grad = 0.0
        d_prev = _second_diff(algo, t - 1, phi_t)
        if d_prev is not None:
            grad = grad + _smooth_norm_grad(d_prev, self.eps)
        d_cent = _second_diff(algo, t, phi_t)
        if d_cent is not None:
            grad = grad - 2.0 * _smooth_norm_grad(d_cent, self.eps)
        d_next = _second_diff(algo, t + 1, phi_t)
        if d_next is not None:
            grad = grad + _smooth_norm_grad(d_next, self.eps)
        return self.lam * grad

    def loss_phi_t(self, phi_t, t, algo):
        d = _second_diff(algo, t, phi_t)
        if d is None:
            return 0.0
        return self.lam * _to_float(_smooth_norm(d, self.eps))


class VariantL2Prior(VariantParamPrior):
    """R_Phi(phi_t) = 0.5 * lam * ||phi_t||_2^2, applied per frame."""

    def __init__(self, lam=1.0):
        self.lam = float(lam)

    def grad_phi_t(self, phi_t, t, algo):
        del t, algo
        return self.lam * phi_t

    def loss_phi_t(self, phi_t, t, algo):
        del t, algo
        return 0.5 * self.lam * _to_float((phi_t * phi_t).sum())


class InvariantL2Prior(InvariantParamPrior):
    """R_theta(theta) = 0.5 * lam * ||theta||_2^2."""

    def __init__(self, lam=1.0):
        self.lam = float(lam)

    def grad_theta(self, theta, algo):
        del algo
        return self.lam * theta

    def loss_theta(self, theta, algo):
        del algo
        return 0.5 * self.lam * _to_float((theta * theta).sum())


__all__ = [
    "TSDPrior",
    "ImageSpacePrior",
    "ZeroPrior",
    "SpatialPrior",
    "TemporalPrior",
    "VariantParamPrior",
    "InvariantParamPrior",
    "SmoothSpatialTV",
    "SmoothTemporalTV",
    "SmoothTemporalPrior",
    "VariantL2Prior",
    "InvariantL2Prior",
]
