"""Explicit regularizers of the regularized objective

    L_reg = 1/2 ||A X - Y||² + R_X(X) + R_Φ(Φ) + R_θ(θ).

R_X acts on the frames x_t, on each frame alone or coupled across the
sequence, like a temporal total variation. R_Φ acts on the per frame
parameters φ_t and R_θ on the shared parameter θ. Every term enters Γ through
its gradient. The gradient of R_X is added to the image space gradient before
it propagates to the parameters, the gradient of R_Φ to the per frame
gradient, and the gradient of R_θ once all frames of the active set have
contributed.

Each term is lam times a sum over the elements it acts on, without
normalization, so the weights of different terms are not comparable. The
smoothed terms use h(d) = sqrt(d² + eps²), a differentiable absolute value.
"""

import torch

def _is_tensor(x):
    return isinstance(x, torch.Tensor)

def _to_float(x):
    if _is_tensor(x):
        return float(x.detach().cpu().item())
    return float(x)

def _match_type(x, like):
    return x.to(device=like.device, dtype=like.dtype, non_blocking=True)

def _smooth_norm(diff, eps):
    """Sum of h over the entries of diff."""
    return torch.sqrt(diff * diff + eps * eps).sum()

def _smooth_norm_grad(diff, eps):
    """Derivative of h at each entry of diff."""
    return diff / torch.sqrt(diff * diff + eps * eps)

def _add_forward_diff_adjoint_(grad, edge_grad, dim):
    """Add Dᵀ edge_grad to grad, where D is the forward difference along dim."""
    n = grad.shape[dim]
    grad.narrow(dim, 0, n - 1).sub_(edge_grad)
    grad.narrow(dim, 1, n - 1).add_(edge_grad)

def _first_diff_grad(prev, center, next_, eps):
    """Derivative at center of Σ h(center - prev) + Σ h(next_ - center),
    skipping a missing neighbor."""
    grad = 0.0
    if prev is not None:
        grad = grad + _smooth_norm_grad(center - prev, eps)
    if next_ is not None:
        grad = grad - _smooth_norm_grad(next_ - center, eps)
    return grad

def _spatial_dim(x, axis_name):
    """The dimension of x for axis 'x', 'y' or 'z', counted from the last one,
    or None when x has too few dimensions."""
    if axis_name == "x":
        return x.ndim - 1
    if axis_name == "y" and x.ndim >= 2:
        return x.ndim - 2
    if axis_name == "z" and x.ndim >= 3:
        return x.ndim - 3
    return None

def _variant_param(algo, t, like):
    if not 0 <= t < algo.T:
        return None
    return _match_type(algo._optimizer.time_variant_params[t][0], like)

class TSDRegularizer:
    """Base class of all explicit regularizers."""

class ImageSpaceRegularizer(TSDRegularizer):
    """R_X, acts on the frames x_t."""

    # The frames grad_x_t reads. The algorithm widens the scope of Γ to it, so
    # a temporal TV term makes the data consistency map 'windowed'.
    temporal_scope = 'framewise'

    def grad_x_t(self, x_t, t, algo):
        del x_t, t, algo
        return 0.0

    def loss_x_t(self, x_t, t, algo):
        del x_t, t, algo
        return 0.0


class SpatialRegularizer(ImageSpaceRegularizer):
    """R_X term that acts on each frame alone."""


class TemporalRegularizer(ImageSpaceRegularizer):
    """R_X term that couples neighboring frames."""
    temporal_scope = 'windowed'
    required_temporal_radius = 1


class VariantParamRegularizer(TSDRegularizer):
    """R_Φ, acts on the per frame parameters φ_t. 

    A term that reads neighboring φ_t declares temporal_scope 'windowed' and
    its reach in required_temporal_radius. The algorithm then widens the scope
    of Γ, and the multi GPU engine gives each device a contiguous run of frames
    with fresh neighbors at its edges instead of dealing frames round robin.
    """

    temporal_scope = 'framewise'
    required_temporal_radius = 0

    def grad_phi_t(self, phi_t, t, algo):
        del phi_t, t, algo
        return 0.0

    def loss_phi_t(self, phi_t, t, algo):
        del phi_t, t, algo
        return 0.0


class InvariantParamRegularizer(TSDRegularizer):
    """R_θ, acts on the shared parameter θ."""

    def grad_theta(self, theta, algo):
        del theta, algo
        return 0.0

    def loss_theta(self, theta, algo):
        del theta, algo
        return 0.0


class SmoothSpatialTV(SpatialRegularizer):
    """Smoothed spatial total variation, R_x(x_t) = lam * Σ_axis Σ h(D_axis x_t),
    where D_axis is the forward difference along each axis in axes."""

    def __init__(self, lam=1.0, eps=1e-3, axes="xyz"):
        self.lam = float(lam)
        self.eps = float(eps)
        self.axes = "".join(dict.fromkeys(axes.lower()))

    def _dims(self, x_t):
        return [d for d in (_spatial_dim(x_t, name) for name in self.axes) if d is not None]

    def grad_x_t(self, x_t, t, algo):
        del t, algo
        if self.lam == 0.0:
            return 0.0

        grad = torch.zeros_like(x_t)
        for dim in self._dims(x_t):
            diff = torch.diff(x_t, dim=dim)
            edge_grad = _smooth_norm_grad(diff, self.eps)
            _add_forward_diff_adjoint_(grad, edge_grad, dim)
        return self.lam * grad

    def loss_x_t(self, x_t, t, algo):
        del t, algo
        value = 0.0
        for dim in self._dims(x_t):
            value = value + _smooth_norm(torch.diff(x_t, dim=dim), self.eps)
        return self.lam * _to_float(value)


class SmoothTemporalTV(TemporalRegularizer):
    """Smoothed temporal total variation, R_X(X) = lam * Σ_{t=1}^{T-1} Σ h(x_t - x_{t-1})."""

    def __init__(self, lam=1.0, eps=1e-3):
        self.lam = float(lam)
        self.eps = float(eps)

    def _cached_x(self, algo, t, like):
        if t not in algo._x_cache:
            return None
        return _match_type(algo._x_cache[t], like)

    def grad_x_t(self, x_t, t, algo):
        if self.lam == 0.0:
            return 0.0

        return self.lam * _first_diff_grad(self._cached_x(algo, t - 1, x_t), x_t,
                                           self._cached_x(algo, t + 1, x_t), self.eps)

    def loss_x_t(self, x_t, t, algo):
        x_next = self._cached_x(algo, t + 1, x_t)
        if x_next is None:
            return 0.0
        return self.lam * _to_float(_smooth_norm(x_next - x_t, self.eps))


def _second_diff(algo, k, like):
    """Second difference φ_{k+1} - 2 φ_k + φ_{k-1}, or None when a neighbor of
    k is out of range."""
    phi_prev = _variant_param(algo, k - 1, like=like)
    phi_k    = _variant_param(algo, k,     like=like)
    phi_next = _variant_param(algo, k + 1, like=like)
    if phi_prev is None or phi_k is None or phi_next is None:
        return None
    return phi_next - 2.0 * phi_k + phi_prev


class VariantSmoothDiff(VariantParamRegularizer):
    """Smoothed difference penalty on the trajectory of φ_t, such as a motion.

    order=1 penalizes first differences, R_Φ(Φ) = lam * Σ_{t=1}^{T-1}
    Σ h(φ_t - φ_{t-1}), the velocity of the trajectory.

    order=2 penalizes second differences, R_Φ(Φ) = lam * Σ_t
    Σ h(φ_{t+1} - 2 φ_t + φ_{t-1}), its acceleration. A motion at constant
    velocity costs nothing, so a smooth sweep is not pulled towards standstill
    as with order=1.

    Acts on φ_t = optimizer.time_variant_params[t][0]. grad_phi_t at frame t
    reads φ from t - order to t + order, so required_temporal_radius equals
    order.
    """

    temporal_scope = 'windowed'

    def __init__(self, lam=1.0, eps=1e-3, order=1):
        if order not in (1, 2):
            raise ValueError(f"VariantSmoothDiff only supports order 1 or 2, got {order!r}")
        self.lam = float(lam)
        self.eps = float(eps)
        self.order = int(order)
        self.required_temporal_radius = self.order

    def grad_phi_t(self, phi_t, t, algo):
        if self.lam == 0.0:
            return 0.0

        if self.order == 1:
            return self.lam * _first_diff_grad(_variant_param(algo, t - 1, phi_t), phi_t,
                                               _variant_param(algo, t + 1, phi_t), self.eps)

        # φ_t enters the second differences at t - 1, t and t + 1 with
        # weights 1, -2 and 1, the stencil of DᵀD.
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
        if self.order == 1:
            phi_next = _variant_param(algo, t + 1, like=phi_t)
            if phi_next is None:
                return 0.0
            return self.lam * _to_float(_smooth_norm(phi_next - phi_t, self.eps))

        d = _second_diff(algo, t, phi_t)
        if d is None:
            return 0.0
        return self.lam * _to_float(_smooth_norm(d, self.eps))


class VariantL2(VariantParamRegularizer):
    """R_Φ(Φ) = 0.5 * lam * Σ_t ||φ_t||², applied per frame."""

    def __init__(self, lam=1.0):
        self.lam = float(lam)

    def grad_phi_t(self, phi_t, t, algo):
        del t, algo
        return self.lam * phi_t

    def loss_phi_t(self, phi_t, t, algo):
        del t, algo
        return 0.5 * self.lam * _to_float((phi_t * phi_t).sum())


class InvariantL2(InvariantParamRegularizer):
    """R_θ(θ) = 0.5 * lam * ||θ||²."""

    def __init__(self, lam=1.0):
        self.lam = float(lam)

    def grad_theta(self, theta, algo):
        del algo
        return self.lam * theta

    def loss_theta(self, theta, algo):
        del algo
        return 0.5 * self.lam * _to_float((theta * theta).sum())


__all__ = [
    "TSDRegularizer",
    "ImageSpaceRegularizer",
    "SpatialRegularizer",
    "TemporalRegularizer",
    "VariantParamRegularizer",
    "InvariantParamRegularizer",
    "SmoothSpatialTV",
    "SmoothTemporalTV",
    "VariantSmoothDiff",
    "VariantL2",
    "InvariantL2",
]
