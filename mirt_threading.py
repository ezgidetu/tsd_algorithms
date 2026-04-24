"""
MIRT (Motion-compensated Iterative Reconstruction Technique) using PyTorch
grid_sample for fully GPU-native differentiable warping.

Reference: Nguyen et al., 2024.

Motion model: parametric translation warp via a custom
``torch.autograd.Function`` that builds the sampling grid on-the-fly during
both forward and backward, saving only the warped frame (~0.47 GB for 501³)
instead of the displacement grid (~1.41 GB).  This reduces peak backward
memory by ≈1.4 GB compared to the standard ``F.affine_grid`` +
``F.grid_sample`` autograd path.

For the ImWIP-based variant (pluggable external warping), see ``mirt_imwip.py``.
"""

import torch
import torch.nn.functional as F
from types import SimpleNamespace

from tsd_algorithms.algo import TSDAlgorithm
from tsd_algorithms.optim import SimpleGDOptimizer


def load_config(path):
    import yaml
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return SimpleNamespace(**cfg)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def mirt(A, y, config_path=None, config=None, x_gt=None, solver=None):
    """MIRT using PyTorch grid_sample — no external warping library required.

    Motion model: frame-wise 2-D or 3-D translation warp parametrized as
    learnable per-frame shift vectors. Gradients flow through
    ``F.grid_sample`` via PyTorch autograd, mirroring the TDDIP pattern.

    :param A: ``tomosipo_dynamic.DynamicOperator``
        Dynamic projection operator (``A.domain_shape = (B, *vol_shape)``).
    :param y: ``torch.Tensor``
        Time series of projection data — must be a GPU tensor.
    :param config_path: str, optional
        Path to YAML config file (used when ``config`` is None).
    :param config: SimpleNamespace, optional
        Pre-loaded config object.  One of ``config_path`` / ``config``
        must be supplied.
    :param x_gt: ground truth for evaluation (optional).
    :param solver: existing :class:`MIRTAlgorithm` to resume (optional).

    :returns:
      - ``(recon, opt_vars, solver)`` if a new solver was created.
      - ``(recon, opt_vars)`` if an existing solver was passed.

    ``opt_vars`` has the same layout as the ImWIP variant:
    ``([x], [[mp_t] for t in range(T)])``
    so that the same walnut analysis code can unpack it.
    """
    if config is None:
        config = load_config(config_path)

    if not hasattr(config, "device"):
        if isinstance(y, torch.Tensor) and y.is_cuda:
            config.device = y.device
        else:
            config.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )

    new_solver = solver is None
    if new_solver:
        solver = MIRTAlgorithm(A, y, config)

    if not getattr(config, "istest", False):
        recon, opt_vars = solver.run(config.n_iter)
        return (recon, opt_vars, solver) if new_solver else (recon, opt_vars)
    else:
        metric_fn = getattr(config, "metric_fn", None)
        recon, metrics = solver.evaluate(x_gt=x_gt, metric_fn=metric_fn)
        return (recon, metrics, solver) if new_solver else (recon, metrics)


# ---------------------------------------------------------------------------
# Grid-sample helpers
# ---------------------------------------------------------------------------

def _norm_shift(shift_voxels, size):
    """Convert voxel shift to normalised grid_sample shift in [-1, 1] space.

    With ``align_corners=True`` the extremes ±1 map to the first/last pixel,
    so one voxel = 2 / (size - 1) in normalised coords.
    """
    return 2.0 * shift_voxels / max(size - 1, 1)


# Per-device persistent grid buffers — allocated once, filled in-place each call.
# Eliminates repeated 1.41 GB alloc/free cycles that fragment PyTorch's memory pool.
_GRID_CACHE: dict = {}


def _make_grid(motion_params_t, vol_shape, device, dtype):
    """Fill (and return) a persistent translation grid in-place.

    For the 3D case the grid is D×H×W×3 ≈ 1.41 GB for 501³.  Allocating it
    fresh on every call fragments PyTorch's CUDA memory pool.  We therefore
    keep one buffer per (device, vol_shape, dtype) and refill it using 1D
    linspace + broadcasting — mathematically identical to affine_grid for a
    pure translation with align_corners=True.
    """
    if len(vol_shape) == 3:
        D, H, W = vol_shape
        mp = motion_params_t.float()
        tz, ty, tx = mp[0], mp[1], mp[2]

        cache_key = (str(device), vol_shape, dtype)
        if cache_key not in _GRID_CACHE:
            _GRID_CACHE[cache_key] = torch.empty(1, D, H, W, 3, device=device, dtype=dtype)
        grid = _GRID_CACHE[cache_key]

        # grid[..., 0] = x (W-axis), grid[..., 1] = y (H-axis), grid[..., 2] = z (D-axis)
        x_c = torch.linspace(-1, 1, W, device=device, dtype=dtype) + _norm_shift(tx, W)
        y_c = torch.linspace(-1, 1, H, device=device, dtype=dtype) + _norm_shift(ty, H)
        z_c = torch.linspace(-1, 1, D, device=device, dtype=dtype) + _norm_shift(tz, D)
        grid[0, :, :, :, 0] = x_c.view(1, 1, W)
        grid[0, :, :, :, 1] = y_c.view(1, H, 1)
        grid[0, :, :, :, 2] = z_c.view(D, 1, 1)
        return grid
    else:
        # 2D grid is only ~1 MB — affine_grid is fine.
        H, W = vol_shape
        ty, tx = motion_params_t[0], motion_params_t[1]
        t_norm = torch.stack([_norm_shift(tx, W), _norm_shift(ty, H)])
        eye = torch.eye(2, device=device, dtype=dtype)
        theta = torch.cat([eye, t_norm.view(2, 1)], dim=1)   # (2, 3)
        return F.affine_grid(theta.unsqueeze(0), (1, 1, H, W), align_corners=True)


def _spatial_diff(x_t, dim):
    """Zero-padded central finite difference of ``x_t`` along spatial dimension ``dim``."""
    ndim = x_t.dim()
    pad = [0] * (2 * ndim)
    idx = 2 * (ndim - 1 - dim)   # F.pad pads last dim first
    pad[idx] = 1
    pad[idx + 1] = 1
    x_pad = F.pad(x_t, pad)
    return (torch.narrow(x_pad, dim, 2, x_t.size(dim)) -
            torch.narrow(x_pad, dim, 0, x_t.size(dim))) / 2.0


class _TranslateFunction(torch.autograd.Function):
    """Memory-efficient pull-warp by a pure translation.

    Saves only the warped output ``x_t`` (~0.47 GB for 501³) to ctx;
    the displacement grid (~1.41 GB) is built on-the-fly in both forward
    and backward and freed immediately, reducing peak backward memory by
    ≈1.4 GB compared to standard ``F.affine_grid`` + ``F.grid_sample``.

    Gradients:

    * ``grad_x``:  adjoint of a pull-warp by ``t`` is a pull-warp by ``-t``,
      computed with a second ``F.grid_sample`` call.
    * ``grad_t[i]``:  ``(grad_out · d_i(x_t)).sum()``  — chain rule through
      the bilinear interpolation, where ``d_i`` is a central finite difference
      in spatial direction ``i``.
    """

    @staticmethod
    def forward(ctx, x, motion_params_t, vol_shape):
        # forward() runs in no-grad mode; inner F.affine_grid / F.grid_sample
        # calls do NOT save anything — the grid is a truly temporary buffer.
        grid = _make_grid(motion_params_t, vol_shape, x.device, x.dtype)
        ndim = len(vol_shape)
        if ndim == 3:
            D, H, W = vol_shape
            x_t = F.grid_sample(
                x.view(1, 1, D, H, W), grid,
                mode="bilinear", padding_mode="zeros", align_corners=True,
            ).squeeze()
        else:
            H, W = vol_shape
            x_t = F.grid_sample(
                x.view(1, 1, H, W), grid,
                mode="bilinear", padding_mode="zeros", align_corners=True,
            ).squeeze()
        ctx.save_for_backward(x_t, motion_params_t)
        ctx.vol_shape = vol_shape
        return x_t

    @staticmethod
    def backward(ctx, grad_out):
        x_t, motion_params_t = ctx.saved_tensors
        vol_shape = ctx.vol_shape
        ndim = len(vol_shape)

        # grad w.r.t. x:  adjoint of T_t is T_{-t} (pull-warp by -t)
        grid_neg = _make_grid(-motion_params_t, vol_shape, grad_out.device, grad_out.dtype)
        if ndim == 3:
            D, H, W = vol_shape
            grad_x = F.grid_sample(
                grad_out.view(1, 1, D, H, W), grid_neg,
                mode="bilinear", padding_mode="zeros", align_corners=True,
            ).squeeze()
        else:
            H, W = vol_shape
            grad_x = F.grid_sample(
                grad_out.view(1, 1, H, W), grid_neg,
                mode="bilinear", padding_mode="zeros", align_corners=True,
            ).squeeze()

        # grad w.r.t. motion_params_t:  grad_t[i] = (grad_out · d_i(x_t)).sum()
        grad_t = torch.zeros(ndim, device=grad_out.device, dtype=grad_out.dtype)
        for i in range(ndim):
            grad_t[i] = (grad_out * _spatial_diff(x_t, i)).sum()

        return grad_x, grad_t, None   # None for non-tensor vol_shape


def _warp_translate(x, motion_params_t, vol_shape):
    """Memory-efficient pull-warp by a 2-D or 3-D translation via ``_TranslateFunction``."""
    if len(vol_shape) not in (2, 3):
        raise ValueError(f"vol_shape must be 2-D or 3-D, got {vol_shape}")
    return _TranslateFunction.apply(x, motion_params_t, vol_shape)


# ---------------------------------------------------------------------------
# Algorithm
# ---------------------------------------------------------------------------

class MIRTAlgorithm(TSDAlgorithm):
    """MIRT with fully GPU-native differentiable warping.

    Parameters managed by :class:`~tsd_algorithms.optim.SimpleGDOptimizer`:

    * ``self.x``            — reference volume ``(D, H, W)`` or ``(H, W)``.
    * ``self.motion_params`` — per-frame translations ``(T, n_motion_params)``.

    Gradient flow: ``backward_upstream_grad`` computes ``grad_x_t`` via ASTRA
    (no autograd); ``backward_downstream_grad`` applies the explicit backward of
    the translation warp (same math as ``_TranslateFunction.backward``) and
    accumulates gradients into ``SimpleGDOptimizer``.  This mirrors
    :class:`~tsd_algorithms.mirt_imwip.MIRTImWIPAlgorithm` so both variants
    are comparable at any iteration count.
    """

    def __init__(self, A, y, config):
        assert isinstance(y, torch.Tensor), (
            "MIRTAlgorithm requires y as a torch.Tensor. "
            "For numpy/ImWIP backend use mirt_imwip instead."
        )

        self.vol_shape = tuple(A.domain_shape[1:])   # (D, H, W) or (H, W)
        n_motion_params = len(self.vol_shape)

        device = getattr(
            config, "device",
            torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        )

        self.x = torch.zeros(self.vol_shape, dtype=torch.float32, device=device)
        self.motion_params = torch.zeros(
            A.num_bins, n_motion_params, dtype=torch.float32, device=device
        )

        optimizer = SimpleGDOptimizer(
            time_invariant_params=[self.x],
            time_variant_params=[[self.motion_params[t]] for t in range(A.num_bins)],
            learning_rate_inv=getattr(config, "lr_inv", 1e-5),
            learning_rate_var=getattr(config, "lr_var", 5e-5),
        )

        super().__init__(
            A,
            y,
            prior=None,
            data_loss=None,
            optimizer=optimizer,
            config=config,
        )

    # ------------------------------------------------------------------
    # Core overrides
    # ------------------------------------------------------------------

    def generate_xt(self, t, requires_grad=False):
        """Warp reference volume by ``self.motion_params[t]``.

        In multi-GPU mode each frame runs on its assigned device so that the
        1.41 GiB affine grid is distributed rather than stacked on cuda:0.
        """
        dev = self._A.device_for(t)
        x    = self._optimizer.get_inv_param(0, dev)
        mp_t = self.motion_params[t].to(dev)
        with torch.no_grad():
            # Call F.grid_sample directly (no _TranslateFunction ctx overhead
            # needed under no_grad).  _make_grid reuses a persistent buffer.
            grid = _make_grid(mp_t, self.vol_shape, dev, x.dtype)
            if len(self.vol_shape) == 3:
                D, H, W = self.vol_shape
                return F.grid_sample(
                    x.view(1, 1, D, H, W), grid,
                    mode="bilinear", padding_mode="zeros", align_corners=True,
                ).squeeze()
            else:
                H, W = self.vol_shape
                return F.grid_sample(
                    x.view(1, 1, H, W), grid,
                    mode="bilinear", padding_mode="zeros", align_corners=True,
                ).squeeze()

    def backward_downstream_grad(self, x_t, grad_x_t, t):
        """Accumulate gradients into ``SimpleGDOptimizer``.

        Mirrors ``_TranslateFunction.backward`` explicitly:

        * ``grad_x``:   pull-warp of ``grad_x_t`` by ``-motion_params[t]``.
        * ``grad_t[i]``: ``(grad_x_t · d_i(x_t)).sum()`` via central differences.
        """
        ndim = len(self.vol_shape)
        dev = grad_x_t.device   # device where this frame's tensors live

        # motion_params[t] lives on self.device; bring to frame device for grid ops
        mp_t = self.motion_params[t].to(dev)

        # grad w.r.t. self.x
        grid_neg = _make_grid(-mp_t, self.vol_shape, dev, grad_x_t.dtype)
        if ndim == 3:
            D, H, W = self.vol_shape
            grad_x = F.grid_sample(
                grad_x_t.view(1, 1, D, H, W), grid_neg,
                mode="bilinear", padding_mode="zeros", align_corners=True,
            ).squeeze()
        else:
            H, W = self.vol_shape
            grad_x = F.grid_sample(
                grad_x_t.view(1, 1, H, W), grid_neg,
                mode="bilinear", padding_mode="zeros", align_corners=True,
            ).squeeze()

        # grad w.r.t. self.motion_params[t]
        grad_t = torch.zeros(ndim, device=dev, dtype=grad_x_t.dtype)
        for i in range(ndim):
            grad_t[i] = (grad_x_t * _spatial_diff(x_t, i)).sum()

        # grad_x stays on `dev`; the optimizer accumulates it per-device and
        # all-reduces to the canonical device after the batch (see update_batch).
        # grad_t is tiny (3 floats) so moving it is negligible.
        self._optimizer.accumulate_grad(
            t,
            grads_invariant=[grad_x],
            grads_variant=[grad_t.to(self.device)],
        )

    def set_eval_mode(self):
        pass   # no neural networks to switch

    # ------------------------------------------------------------------
    # Opt-vars / evaluation
    # ------------------------------------------------------------------

    def get_opt_vars(self):
        """Return parameters in the same format as the ImWIP variant.

        Returns ``([x], [[mp_t] for t in range(T)])`` so that the walnut
        analysis script can unpack it identically::

            x0_hat, trans_opt = opt_vars
            x0_hat    = x0_hat[0]
            trans_opt = np.array([p[0].cpu().numpy() for p in trans_opt])
        """
        return (
            [self.x.detach().clone()],
            [[self.motion_params[t].detach().clone()] for t in range(self.T)],
        )

    def evaluate(self, x_gt=None, metric_fn=None):
        _, metrics = super().evaluate(x_gt=x_gt, metric_fn=metric_fn)
        return self.get_opt_vars(), metrics
