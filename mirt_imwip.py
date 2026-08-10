import numpy as np
import torch
import yaml
import imwip

from types import SimpleNamespace
from tsd_algorithms.optim import GDOptimizer
from tsd_algorithms.algo import TSDAlgorithm 

def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return SimpleNamespace(**cfg)

def mirt_imwip(A, y, M, config_path, x_gt=None, solver=None):
    """MIRT (Nguyen et al., 2024) using ImWIP for differentiable warping.

    The motion model M is supplied as a callable that wraps ImWIP operators,
    keeping the warping library pluggable (see mirt_tsd_walnut.py for example).
    For a fully PyTorch / GPU-native variant without ImWIP, use ``mirt`` instead.

    :param A: `tomosipo_dynamic.DynamicOperator`
        Dynamic projection operator
    :param y: `torch.Tensor` or `np.ndarray`
        Time series of projection data
    :param M: callable
        A function that takes a group of motion parameters and returns a
        ``pylops.VStack`` of frame-wise warping operators
        (e.g., ``imwip.AffineWarpingOperator3D``).
    :param config_path: str
         Path to configuration YAML
    :param x_gt: `torch.Tensor` or None (optional)
         Ground truth dynamic volume for evaluation (optional)
    :param solver: Solver or None (optional)
         If ``solver`` is None, create one from scratch; otherwise resume.

    :returns:
      - If solver was None:  (recon, opt_vars, solver)
      - If solver was passed: (recon, opt_vars)
    """
    opt = load_config(config_path)

    if not hasattr(opt, "device"):
        opt.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    new_solver = solver is None
    if new_solver:
        solver = MIRTImWIPAlgorithm(A, y, M, opt)
        
    if not getattr(opt, "istest", False):
        recon, opt_vars = solver.run(opt.n_iter)
        return (recon, opt_vars, solver) if new_solver else (recon, opt_vars)
    else:
        metric_fn = getattr(opt, "metric_fn", None)
        (recon, opt_vars), metrics = solver.evaluate(x_gt=x_gt, metric_fn=metric_fn)
        return (recon, opt_vars, metrics, solver) if new_solver else (recon, opt_vars, metrics)


class MIRTImWIPAlgorithm(TSDAlgorithm):
    """MIRT with an external ImWIP-based motion model (pluggable warping)."""

    def __init__(self, A, y, M_fn, config, motion_dof=("trans",), n_motion_params=None):
        """
        :param motion_dof: sequence passed as ``imwip.diff``'s ``to=`` argument
            in downstream_grads, naming which degrees of freedom M_fn's motion
            parameters actually are (e.g. ``("trans",)`` or ``("trans", "rot")``).
            Defaults to translation-only, matching every M_fn shipped so far.
        :param n_motion_params: parameters per frame that M_fn expects to
            receive. Must match M_fn's own convention for motion_dof; the
            default (None) falls back to one parameter per non-singleton
            spatial axis, correct only for the translation-only default above.
        """
        self.shape = tuple(A.domain_shape[1:])   # (nx, ny, nz)
        self.N = int(np.prod(self.shape))
        self.M_fn = M_fn
        self.motion_dof = list(motion_dof)
        # Cache of M_fn(motion_params): motion_params is constant across every
        # frame's prior_map/downstream_grads call within a step (only
        # optimizer.step() between steps changes it), so rebuilding the full
        # T-frame operator stack on every one of those 2T calls is redundant.
        self._M_cache = None
        self._M_cache_key = None

        # Decide backend for internal vars *from y* before calling super
        is_torch_backend = isinstance(y, torch.Tensor)

        if n_motion_params is None:
            # Translation-only default: one parameter per non-singleton axis.
            n_motion_params = sum(s > 1 for s in self.shape)

        if is_torch_backend:
            device = getattr(config, "device",
                             torch.device("cuda" if torch.cuda.is_available() else "cpu"))
            self.x = torch.zeros(self.N, dtype=torch.float32, device=device)
            self.motion_params = torch.zeros(
                (A.num_bins, n_motion_params), dtype=torch.float32, device=device
            )
        else:
            self.x = np.zeros(self.N, dtype=np.float32)
            self.motion_params = np.zeros(
                (A.num_bins, n_motion_params), dtype=np.float32
            )

        optimizer = GDOptimizer(
            time_invariant_params=[self.x],
            time_variant_params=[[self.motion_params[t]] for t in range(A.num_bins)],
            learning_rate_inv=getattr(config, "lr_inv", 1e-2),
            learning_rate_var=getattr(config, "lr_var", 1e-5),
        )

        super().__init__(A, y, optimizer=optimizer, config=config)

    def _to_numpy(self, t: torch.Tensor) -> np.ndarray:
        """Detach and move tensor to CPU numpy. No-op for numpy arrays."""
        if isinstance(t, torch.Tensor):
            return t.detach().cpu().numpy()
        return np.asarray(t)

    def _get_M(self):
        """M_fn(motion_params), rebuilt only when motion_params has actually
        changed since the last call (i.e. once per optimizer step, not once
        per frame per call).  The cached key is always a copy: _to_numpy can
        alias self.motion_params' own memory (np.asarray is a no-op on an
        already-numpy array), so comparing against a live view would never
        detect an in-place update from optimizer.step().
        """
        mp_np = self._to_numpy(self.motion_params)
        if self._M_cache is None or not np.array_equal(mp_np, self._M_cache_key):
            self._M_cache = self.M_fn(mp_np)
            self._M_cache_key = mp_np.copy()
        return self._M_cache

    def prior_map(self, t, state=None, requires_grad=False):
        """
        Evaluate the frame-wise prior map from current x and motion_params.

        Returns:
            - torch.Tensor on self.device if backend is torch
            - np.ndarray if backend is numpy
        """
        del state, requires_grad
        M_cur = self._get_M()
        M_t = M_cur.ops[t]

        if self.is_torch:
            x_np  = self._to_numpy(self.x)
            xt_np = np.asarray(M_t @ x_np, dtype=np.float32)
            return torch.from_numpy(xt_np).view(*self.shape).to(self.device), None

        xt_flat = np.asarray(M_t @ self.x, dtype=np.float32)
        return xt_flat.reshape(self.shape), None

    def downstream_grads(self, x_t, grad_x_t, t):
        M_cur = self._get_M()
        M_t   = M_cur.ops[t]

        if self.is_torch:
            gx_np = self._to_numpy(grad_x_t).ravel().astype(np.float32)
            x_np  = self._to_numpy(self.x)

            grad_x0_np = np.asarray(M_t.T @ gx_np, dtype=np.float32)
            grad_x0    = torch.from_numpy(grad_x0_np).to(self.device)

            dMx_op     = imwip.diff(M_t, x_np, to=self.motion_dof)[0]
            grad_p_np  = np.asarray(dMx_op.T @ gx_np, dtype=np.float32)
            grad_param = torch.from_numpy(grad_p_np).to(self.device)

        else:
            gx = np.asarray(grad_x_t, dtype=np.float32).ravel()

            grad_x0 = np.asarray(M_t.T @ gx, dtype=np.float32)

            dMx_op    = imwip.diff(M_t, self.x, to=self.motion_dof)[0]
            grad_param = np.asarray(dMx_op.T @ gx, dtype=np.float32)

        self._optimizer.accumulate_grad(t, [grad_x0], [grad_param])
    
    def get_opt_vars(self):
        return self.x, self.motion_params

    def evaluate(self, x_gt=None, metric_fn=None):
        _, metrics = super().evaluate(x_gt=x_gt, metric_fn=metric_fn)
        return self.get_opt_vars(), metrics
