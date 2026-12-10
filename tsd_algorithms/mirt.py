from types import SimpleNamespace

import torch
import torch.nn.functional as F
import yaml

from tomosipo_dynamic.DynamicData import is_dynamic_data
from tsd_algorithms.algo import TSDAlgorithm
from tsd_algorithms.optim import GDOptimizer


def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return SimpleNamespace(**cfg)


def mirt(A, y, config_path=None, config=None, x_gt=None, solver=None):
    if config is None:
        config = load_config(config_path)

    torch.manual_seed(config.seed)
    if not hasattr(config, "device"):
        config.device = y.device if isinstance(y, torch.Tensor) and y.is_cuda else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    new_solver = solver is None
    if new_solver:
        solver = MIRTAlgorithm(A, y, config)

    if not getattr(config, "istest", False):
        recon, opt_vars = solver.run(config.n_iter)
        return (recon, opt_vars, solver) if new_solver else (recon, opt_vars)

    metric_fn = getattr(config, "metric_fn", None)
    recon, metrics = solver.evaluate(x_gt=x_gt, metric_fn=metric_fn)
    return (recon, metrics, solver) if new_solver else (recon, metrics)


# ---------------------------------------------------------------------------
# Translation motion operator
# ---------------------------------------------------------------------------
# Bundles the three operations the backbone needs from any motion model:
#   forward(x, p_t)        — apply warp:             x_t = M_t(p_t) x_0
#   adjoint(grad, p_t)     — adjoint warp:            M_t(p_t)^T grad
#   param_grad(grad, x_t)  — gradient w.r.t. p_t:    dM_t/dp_t · x_0 dotted with grad
#
# All three are analytic (no autograd through grid_sample), saving ~1.41 GB
# of grid storage versus letting PyTorch track the backward.

def _norm_shift(shift_voxels, size):
    return 2.0 * shift_voxels / max(size - 1, 1)


_GRID_CACHE = {}


def _make_grid(params_t, vol_shape, device, dtype):
    if len(vol_shape) == 3:
        D, H, W = vol_shape
        tz, ty, tx = params_t.float()
        key = (str(device), vol_shape, dtype)
        if key not in _GRID_CACHE:
            _GRID_CACHE[key] = torch.empty(1, D, H, W, 3, device=device, dtype=dtype)
        grid = _GRID_CACHE[key]
        grid[0, :, :, :, 0] = (torch.linspace(-1, 1, W, device=device, dtype=dtype) + _norm_shift(tx, W)).view(1, 1, W)
        grid[0, :, :, :, 1] = (torch.linspace(-1, 1, H, device=device, dtype=dtype) + _norm_shift(ty, H)).view(1, H, 1)
        grid[0, :, :, :, 2] = (torch.linspace(-1, 1, D, device=device, dtype=dtype) + _norm_shift(tz, D)).view(D, 1, 1)
        return grid

    H, W = vol_shape
    ty, tx = params_t.float()
    shift = torch.stack([_norm_shift(tx, W), _norm_shift(ty, H)])
    theta = torch.cat([torch.eye(2, device=device, dtype=dtype), shift.view(2, 1)], dim=1)
    return F.affine_grid(theta.unsqueeze(0), (1, 1, H, W), align_corners=True)


def _apply_grid_sample(x, params_t, vol_shape):
    grid = _make_grid(params_t, vol_shape, x.device, x.dtype)
    return F.grid_sample(
        x.view(1, 1, *vol_shape), grid,
        mode="bilinear", padding_mode="zeros", align_corners=True,
    ).squeeze()


def _spatial_diff(x_t, dim):
    ndim = x_t.dim()
    pad = [0] * (2 * ndim)
    idx = 2 * (ndim - 1 - dim)
    pad[idx] = pad[idx + 1] = 1
    x_pad = F.pad(x_t, pad)
    return (torch.narrow(x_pad, dim, 2, x_t.size(dim)) - torch.narrow(x_pad, dim, 0, x_t.size(dim))) / 2.0


class TranslationMotionOperator:
    """Pure-translation warp over a regular grid, with analytic adjoint and parameter gradient.

    Implements the interface expected by MIRTAlgorithm — and by any MIRT variant
    that substitutes a different differentiable motion model (e.g. ImWIP, B-splines):

        forward(x, p_t)        ->  x_t      = M_t(p_t) x_0
        adjoint(grad, p_t)     ->  grad_x0  = M_t(p_t)^T grad
        param_grad(grad, x_t)  ->  grad_p_t   (shape: n_params,)
    """

    def __init__(self, vol_shape):
        if len(vol_shape) not in (2, 3):
            raise ValueError(f"vol_shape must be 2-D or 3-D, got {vol_shape}")
        self.vol_shape = vol_shape

    def forward(self, x, params_t):
        return _apply_grid_sample(x, params_t, self.vol_shape)

    def adjoint(self, grad, params_t):
        # Translation adjoint = reverse translation.
        return _apply_grid_sample(grad, -params_t, self.vol_shape)

    def param_grad(self, grad, x_t):
        # d/dp_i [grid_sample(x, grid(p))] · v  =  sum_pos v[pos] * (dx/d_i at warped pos)
        return torch.stack([
            (grad * _spatial_diff(x_t, i)).sum()
            for i in range(len(self.vol_shape))
        ])


# ---------------------------------------------------------------------------
# Algorithm
# ---------------------------------------------------------------------------

class MIRTAlgorithm(TSDAlgorithm):
    def __init__(self, A, y, config):
        if not isinstance(y[0] if is_dynamic_data(y) else y, torch.Tensor):
            raise TypeError("MIRTAlgorithm requires y as torch tensors")

        self.config = config
        self.device = torch.device(config.device)
        self.vol_shape = tuple(A.domain_shape[1:])

        self.x = torch.zeros(self.vol_shape, dtype=torch.float32, device=self.device)
        self._motion_op = TranslationMotionOperator(self.vol_shape)

        # p_t lives only in the optimizer's per-frame slot, phi_t of the backbone.
        optimizer = GDOptimizer(
            time_invariant_params=[self.x],
            time_variant_params=[[torch.zeros(len(self.vol_shape), dtype=torch.float32,
                                              device=self.device)] for _ in range(A.num_bins)],
            learning_rate_inv=getattr(config, "lr_inv", 1e-5),
            learning_rate_var=getattr(config, "lr_var", 5e-5),
        )

        super().__init__(
            A, y, optimizer=optimizer, config=config,
            image_space_regularizer=[p for p in (getattr(config, "spatial_regularizer", None),
                                           getattr(config, "temporal_regularizer", None))
                               if p is not None],
            variant_regularizer=getattr(config, "variant_regularizer", None),
            invariant_regularizer=getattr(config, "invariant_regularizer", None),
        )

    # ---------- backbone overrides ----------

    def prior_map(self, t, state=None, requires_grad=False):
        del state, requires_grad
        dev = self._A.device_for(t)
        x = self._optimizer.time_invariant_params[0].to(dev)
        motion_t = self._optimizer.time_variant_params[t][0].to(dev)
        with torch.no_grad():
            return self._motion_op.forward(x, motion_t), None

    def downstream_grads(self, x_t, grad_x_t, t):
        dev = grad_x_t.device
        p_t = self._optimizer.time_variant_params[t][0]
        motion_t = p_t.to(dev)
        with torch.no_grad():
            grad_x0 = self._motion_op.adjoint(grad_x_t, motion_t)
            grad_p  = self._motion_op.param_grad(grad_x_t, x_t).to(p_t.device)
            if self.variant_regularizer is not None:
                grad_p = grad_p + self.variant_regularizer.grad_phi_t(p_t, t, self)
        self._optimizer.accumulate_grad(t, grads_invariant=[grad_x0], grads_variant=[grad_p])

    def get_opt_vars(self):
        return self.x, torch.stack([p[0].to(self.device) for p in self._optimizer.time_variant_params])

    def evaluate(self, x_gt=None, metric_fn=None):
        _, metrics = super().evaluate(x_gt=x_gt, metric_fn=metric_fn)
        return self.get_opt_vars(), metrics


# The paper calls this method SAMCIRT (Nguyen et al., 2024)
SAMCIRTAlgorithm = MIRTAlgorithm
samcirt = mirt
