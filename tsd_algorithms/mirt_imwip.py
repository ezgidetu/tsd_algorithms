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
        ``pylops.VStack`` of framewise warping operators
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

        if n_motion_params is None:
            # Translation-only default: one parameter per non-singleton axis.
            n_motion_params = sum(s > 1 for s in self.shape)

        device = getattr(config, "device",
                         torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        self.x = torch.zeros(self.N, dtype=torch.float32, device=device)
        new_p = lambda: torch.zeros(n_motion_params, dtype=torch.float32, device=device)

        # p_t lives only in the optimizer's per-frame slot, phi_t of the backbone.
        optimizer = GDOptimizer(
            time_invariant_params=[self.x],
            time_variant_params=[[new_p()] for _ in range(A.num_bins)],
            learning_rate_inv=getattr(config, "lr_inv", 1e-2),
            learning_rate_var=getattr(config, "lr_var", 1e-5),
        )

        super().__init__(A, y, optimizer=optimizer, config=config)

    def _to_numpy(self, t: torch.Tensor) -> np.ndarray:
        """Detach and move tensor to CPU numpy."""
        return t.detach().cpu().numpy()

    def _motion_params(self):
        """The per-frame slots stacked into one (T, n) array."""
        return np.stack([self._to_numpy(p[0]) for p in self._optimizer.time_variant_params])

    def _get_M(self):
        """M_fn(motion_params), rebuilt only when motion_params has actually
        changed since the last call (i.e. once per optimizer step, not once
        per frame per call).  The cached key is always a copy, so an in-place
        update from optimizer.step() is detected.
        """
        mp_np = self._motion_params()
        if self._M_cache is None or not np.array_equal(mp_np, self._M_cache_key):
            self._M_cache = self.M_fn(mp_np)
            self._M_cache_key = mp_np.copy()
        return self._M_cache

    def prior_map(self, t, state=None, requires_grad=False):
        """Evaluate the framewise prior map from current x and motion_params,
        as a torch.Tensor on self.device."""
        del state, requires_grad
        M_cur = self._get_M()
        M_t = M_cur.ops[t]

        x_np  = self._to_numpy(self.x)
        xt_np = np.asarray(M_t @ x_np, dtype=np.float32)
        return torch.from_numpy(xt_np).view(*self.shape).to(self.device), None

    def downstream_grads(self, x_t, grad_x_t, t):
        M_cur = self._get_M()
        M_t   = M_cur.ops[t]

        gx_np = self._to_numpy(grad_x_t).ravel().astype(np.float32)
        x_np  = self._to_numpy(self.x)

        grad_x0_np = np.asarray(M_t.T @ gx_np, dtype=np.float32)
        grad_x0    = torch.from_numpy(grad_x0_np).to(self.device)

        dMx_op     = imwip.diff(M_t, x_np, to=self.motion_dof)[0]
        grad_p_np  = np.asarray(dMx_op.T @ gx_np, dtype=np.float32)
        grad_param = torch.from_numpy(grad_p_np).to(self.device)

        self._optimizer.accumulate_grad(t, [grad_x0], [grad_param])
    
    def get_opt_vars(self):
        return self.x, self._motion_params()

    def evaluate(self, x_gt=None, metric_fn=None):
        _, metrics = super().evaluate(x_gt=x_gt, metric_fn=metric_fn)
        return self.get_opt_vars(), metrics
