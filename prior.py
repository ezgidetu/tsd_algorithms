from abc import ABC, abstractmethod
import numpy as np
import torch

def _is_tensor(x):
    return isinstance(x, torch.Tensor)

def _forward_grads(x):
    """Compute forward differences in z,y,x for a 3D volume. x shape: (..., D, H, W)"""
    dx = x[..., :, :, 1:] - x[..., :, :, :-1]
    dy = x[..., :, 1:, :] - x[..., :, :-1, :]
    dz = x[..., 1:, :, :] - x[..., :-1, :, :]
    return dx, dy, dz

# ---------------------------------------------------------------------------
# Image-space priors  (R_x and R_seq in the objective)
# ---------------------------------------------------------------------------

class TSDPrior(ABC):
    """Base class for all regularizers in the TSD framework."""

    def grad_x_t(self, x_t, t, algo):
        """Return ∇_{x_k} R, same type/shape as x_t. Default: no contribution."""
        return 0.0

    def loss_x_t(self, x_t, t, algo):
        """Optional scalar prior value for logging."""
        return 0.0


class ZeroPrior(TSDPrior):
    def grad_x_t(self, x_t, t, algo):
        return 0.0 * x_t

    def loss_x_t(self, x_t, t, algo):
        return 0.0


class SpatialPrior(TSDPrior):
    """R_x: acts independently on each frame (no cross-frame coupling)."""

    @abstractmethod
    def grad_x_t(self, x_t, t, algo):
        raise NotImplementedError


class TemporalPrior(TSDPrior):
    """R_seq: couples neighboring frames; accesses algo._x_cache for x_{k±1}."""

    @abstractmethod
    def grad_x_t(self, x_t, t, algo):
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Parameter-space priors  (R_phi and R_theta in the objective)
# ---------------------------------------------------------------------------

class VariantParamPrior(TSDPrior):
    """R_phi: regularizer on time-variant parameters φ_k.

    Its gradient is added directly to ∇_{φ_k} L in the downstream step,
    without passing through the Jacobian of G.
    """

    @abstractmethod
    def grad_phi_k(self, phi_k, k, algo):
        """Return ∇_{φ_k} R_phi(φ_k), same type/shape as phi_k."""
        raise NotImplementedError


class InvariantParamPrior(TSDPrior):
    """R_theta: regularizer on time-invariant parameters θ.

    Its gradient is added directly to ∇_θ L in the downstream step,
    without passing through the Jacobian of G.
    """

    @abstractmethod
    def grad_theta(self, theta, algo):
        """Return ∇_θ R_theta(θ), same type/shape as θ."""
        raise NotImplementedError


#### DIFFERENTIABLE TOTAL-VARIATION ####

class SmoothSpatialTV(SpatialPrior):
    def __init__(self, lam=1.0, eps=1e-3, axes='xyz'):
        """
        lam: regularization weight λ_s
        eps: smoothing parameter ε for sqrt(g^2 + eps^2)
        axes: string specifying which axes to include in TV
              'xyz' (default): all three directions
              'xy': only x and y directions
              'z': only z direction
              Any combination of 'x', 'y', 'z'
        """
        self.lam = lam
        self.eps = eps
        self.axes = axes.lower()
        self.use_x = 'x' in self.axes
        self.use_y = 'y' in self.axes
        self.use_z = 'z' in self.axes

    def _div(self, px, py, pz, shape):
        """
        Compute discrete divergence of (px, py, pz) with backward differences.
        Assumes px,py,pz are defined on edges, output shape=shape.
        """
        if _is_tensor(px):
            device = px.device
            dtype = px.dtype
            zero = lambda s: torch.zeros(s, device=device, dtype=dtype)
        else:
            zero = lambda s: np.zeros(s, dtype=px.dtype)

        # Divergence in x
        divx = zero(shape)
        divx[..., :, :, 0] = px[..., :, :, 0]
        divx[..., :, :, 1:-1] = px[..., :, :, 1:-1] - px[..., :, :, 0:-2]
        divx[..., :, :, -1] = -px[..., :, :, -1]

        # Divergence in y
        divy = zero(shape)
        divy[..., :, 0, :] = py[..., :, 0, :]
        divy[..., :, 1:-1, :] = py[..., :, 1:-1, :] - py[..., :, 0:-2, :]
        divy[..., :, -1, :] = -py[..., :, -1, :]

        # Divergence in z
        divz = zero(shape)
        divz[..., 0, :, :] = pz[..., 0, :, :]
        divz[..., 1:-1, :, :] = pz[..., 1:-1, :, :] - pz[..., 0:-2, :, :]
        divz[..., -1, :, :] = -pz[..., -1, :, :]

        return divx + divy + divz

    def grad_x_t(self, x_t, t, algo):
        """
        x_t: torch.Tensor or np.ndarray with shape (..., D, H, W)
        returns: ∂(λ_s R_s)/∂x_t, same shape as x_t

        Note: When axes are selected independently (not all xyz), computes
        anisotropic TV by treating each direction independently.
        """
        if self.lam == 0.0:
            return 0.0
        dx, dy, dz = _forward_grads(x_t)

        if _is_tensor(x_t):
            eps2 = self.eps * self.eps
            px_full = torch.zeros_like(x_t)
            py_full = torch.zeros_like(x_t)
            pz_full = torch.zeros_like(x_t)

            # When all axes are selected, use coupled norm
            if self.use_x and self.use_y and self.use_z:
                # Coupled isotropic TV - need compatible shapes
                # Use minimum dimensions for norm calculation
                min_shape = [min(dx.shape[i], dy.shape[i], dz.shape[i]) for i in range(len(dx.shape))]
                dx_crop = dx[..., :min_shape[-3], :min_shape[-2], :min_shape[-1]]
                dy_crop = dy[..., :min_shape[-3], :min_shape[-2], :min_shape[-1]]
                dz_crop = dz[..., :min_shape[-3], :min_shape[-2], :min_shape[-1]]
                norm = torch.sqrt(dx_crop**2 + dy_crop**2 + dz_crop**2 + eps2)
                px_full[..., :min_shape[-3], :min_shape[-2], :min_shape[-1]] = dx_crop / norm
                py_full[..., :min_shape[-3], :min_shape[-2], :min_shape[-1]] = dy_crop / norm
                pz_full[..., :min_shape[-3], :min_shape[-2], :min_shape[-1]] = dz_crop / norm
            else:
                # Anisotropic TV - treat each axis independently
                if self.use_x:
                    norm_x = torch.sqrt(dx**2 + eps2)
                    px_full[..., :, :, :-1] = dx / norm_x
                if self.use_y:
                    norm_y = torch.sqrt(dy**2 + eps2)
                    py_full[..., :, :-1, :] = dy / norm_y
                if self.use_z:
                    norm_z = torch.sqrt(dz**2 + eps2)
                    pz_full[..., :-1, :, :] = dz / norm_z

        else:
            eps2 = self.eps * self.eps
            px_full = np.zeros_like(x_t)
            py_full = np.zeros_like(x_t)
            pz_full = np.zeros_like(x_t)

            # When all axes are selected, use coupled norm
            if self.use_x and self.use_y and self.use_z:
                # Coupled isotropic TV - need compatible shapes
                min_shape = [min(dx.shape[i], dy.shape[i], dz.shape[i]) for i in range(len(dx.shape))]
                dx_crop = dx[..., :min_shape[-3], :min_shape[-2], :min_shape[-1]]
                dy_crop = dy[..., :min_shape[-3], :min_shape[-2], :min_shape[-1]]
                dz_crop = dz[..., :min_shape[-3], :min_shape[-2], :min_shape[-1]]
                norm = np.sqrt(dx_crop**2 + dy_crop**2 + dz_crop**2 + eps2)
                px_full[..., :min_shape[-3], :min_shape[-2], :min_shape[-1]] = dx_crop / norm
                py_full[..., :min_shape[-3], :min_shape[-2], :min_shape[-1]] = dy_crop / norm
                pz_full[..., :min_shape[-3], :min_shape[-2], :min_shape[-1]] = dz_crop / norm
            else:
                # Anisotropic TV - treat each axis independently
                if self.use_x:
                    norm_x = np.sqrt(dx**2 + eps2)
                    px_full[..., :, :, :-1] = dx / norm_x
                if self.use_y:
                    norm_y = np.sqrt(dy**2 + eps2)
                    py_full[..., :, :-1, :] = dy / norm_y
                if self.use_z:
                    norm_z = np.sqrt(dz**2 + eps2)
                    pz_full[..., :-1, :, :] = dz / norm_z

        div_p = self._div(px_full, py_full, pz_full, x_t.shape)
        # gradient is λ_s * (-div)
        return self.lam * (-div_p)

    def loss_x_t(self, x_t, t, algo):
        dx, dy, dz = _forward_grads(x_t)
        eps2 = self.eps * self.eps

        if _is_tensor(x_t):
            tv = 0.0
            # When all axes selected, use coupled norm
            if self.use_x and self.use_y and self.use_z:
                min_shape = [min(dx.shape[i], dy.shape[i], dz.shape[i]) for i in range(len(dx.shape))]
                dx_crop = dx[..., :min_shape[-3], :min_shape[-2], :min_shape[-1]]
                dy_crop = dy[..., :min_shape[-3], :min_shape[-2], :min_shape[-1]]
                dz_crop = dz[..., :min_shape[-3], :min_shape[-2], :min_shape[-1]]
                tv = torch.sqrt(dx_crop**2 + dy_crop**2 + dz_crop**2 + eps2).sum()
            else:
                # Anisotropic - sum independent norms
                if self.use_x:
                    tv = tv + torch.sqrt(dx**2 + eps2).sum()
                if self.use_y:
                    tv = tv + torch.sqrt(dy**2 + eps2).sum()
                if self.use_z:
                    tv = tv + torch.sqrt(dz**2 + eps2).sum()
            return float(self.lam * tv.detach().cpu().item() if isinstance(tv, torch.Tensor) else self.lam * tv)
        else:
            tv = 0.0
            # When all axes selected, use coupled norm
            if self.use_x and self.use_y and self.use_z:
                min_shape = [min(dx.shape[i], dy.shape[i], dz.shape[i]) for i in range(len(dx.shape))]
                dx_crop = dx[..., :min_shape[-3], :min_shape[-2], :min_shape[-1]]
                dy_crop = dy[..., :min_shape[-3], :min_shape[-2], :min_shape[-1]]
                dz_crop = dz[..., :min_shape[-3], :min_shape[-2], :min_shape[-1]]
                tv = np.sqrt(dx_crop**2 + dy_crop**2 + dz_crop**2 + eps2).sum()
            else:
                # Anisotropic - sum independent norms
                if self.use_x:
                    tv = tv + np.sqrt(dx**2 + eps2).sum()
                if self.use_y:
                    tv = tv + np.sqrt(dy**2 + eps2).sum()
                if self.use_z:
                    tv = tv + np.sqrt(dz**2 + eps2).sum()
            return float(self.lam * tv)


class SmoothTemporalTV(TemporalPrior):
    def __init__(self, lam=1.0, eps=1e-3):
        """
        lam: temporal regularization weight λ_t
        eps: smoothing parameter ε for sqrt(Δ^2 + eps^2)
        """
        self.lam = lam
        self.eps = eps

    def grad_x_t(self, x_t, t, algo):
        """
        x_t: x_t at time index t (torch or numpy), shape (..., D, H, W)
        algo: must expose algo._x_cache (dict: frame index -> cached x_t)
              and algo.T (total number of frames)
        """
        T = algo.T
        g = 0.0

        if t > 0 and (t - 1) in algo._x_cache:
            x_prev = algo._x_cache[t - 1]
            diff_prev = x_t - x_prev
            if _is_tensor(x_t):
                term_prev = diff_prev / torch.sqrt(diff_prev**2 + self.eps**2)
            else:
                term_prev = diff_prev / np.sqrt(diff_prev**2 + self.eps**2)
            g = g + term_prev

        if t < T - 1 and (t + 1) in algo._x_cache:
            x_next = algo._x_cache[t + 1]
            diff_next = x_t - x_next
            if _is_tensor(x_t):
                term_next = diff_next / torch.sqrt(diff_next**2 + self.eps**2)
            else:
                term_next = diff_next / np.sqrt(diff_next**2 + self.eps**2)
            g = g + term_next

        return self.lam * g

    def loss_x_t(self, x_t, t, algo):
        T = algo.T
        val = 0.0
        if t < T - 1 and (t + 1) in algo._x_cache:
            diff = algo._x_cache[t + 1] - x_t
            if _is_tensor(x_t):
                tv = torch.sqrt(diff**2 + self.eps**2).sum()
                val += tv.detach().cpu().item()
            else:
                tv = np.sqrt(diff**2 + self.eps**2).sum()
                val += tv

        return float(self.lam * val)
