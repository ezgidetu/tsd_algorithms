"""SAMCIRT, simultaneous affine motion compensated image reconstruction.

The constructor declares the state, the time invariant θ and the per
frame φ_t, and gives them to an optimizer. prior_map generates frame t from the
state, and downstream_grads routes the image space gradient
A_tᵀ(A_t x_t - y_t), which the backbone computes, back to the state. Active
sets, multiple GPUs, regularizers, rebinning and checkpoints come from the
backbone.

The motion model M_t(p_t) is not part of the method. The user passes it as
motion, or as config.motion, any object with these four members

    n_params                        number of motion parameters per frame
    forward(x_0, p_t)               x_t = M_t(p_t) x_0
    adjoint(grad, p_t)              M_t(p_t)ᵀ grad, the gradient for x_0
    param_grad(grad, x_0, p_t, x_t) the gradient for p_t, one entry per parameter

examples/motion_grid.py has a translation on the voxel grid and
examples/motion_imwip.py a warp of the ImWIP library, both usable unchanged.
"""

import torch

from tsd_algorithms.algo import TSDAlgorithm, load_config
from tsd_algorithms.optim import GDOptimizer


def mirt(A, y, config_path=None, config=None, x_gt=None, solver=None, motion=None):
    if config is None:
        config = load_config(config_path)

    torch.manual_seed(config.seed)
    if not hasattr(config, "device"):
        config.device = y.device if isinstance(y, torch.Tensor) and y.is_cuda else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    if motion is not None:
        config.motion = motion

    new_solver = solver is None
    if new_solver:
        solver = MIRTAlgorithm(A, y, config)

    if not getattr(config, "istest", False):
        recon, opt_vars = solver.run(config.n_iter)
        return (recon, opt_vars, solver) if new_solver else (recon, opt_vars)

    metric_fn = getattr(config, "metric_fn", None)
    recon, metrics = solver.evaluate(x_gt=x_gt, metric_fn=metric_fn)
    return (recon, metrics, solver) if new_solver else (recon, metrics)


class MIRTAlgorithm(TSDAlgorithm):
    """SAMCIRT. Frame t is x_t = M_t(p_t) x_0, the reference volume x_0 warped
    by the motion parameters p_t. x_0 is the time invariant parameter θ and p_t
    the per frame parameter φ_t, both updated by gradient descent. There is no
    hidden state."""

    def __init__(self, A, y, config):
        self.device = torch.device(config.device)
        self.vol_shape = tuple(A.domain_shape[1:])
        # Read from config, which the multi GPU workers receive, so they use the same model.
        self._motion_op = config.motion

        # θ is the reference volume x_0 and φ_t the motion parameters p_t of frame t.
        self.x = torch.zeros(self.vol_shape, dtype=torch.float32, device=self.device)
        p = [[torch.zeros(self._motion_op.n_params, dtype=torch.float32, device=self.device)]
             for _ in range(A.num_bins)]
        optimizer = GDOptimizer(
            time_invariant_params=[self.x],
            time_variant_params=p,
            learning_rate_inv=getattr(config, "lr_inv", 1e-5),
            learning_rate_var=getattr(config, "lr_var", 5e-5),
        )
        super().__init__(A, y, optimizer=optimizer, config=config)

    def prior_map(self, t, state=None, requires_grad=False):
        p_t = self._optimizer.time_variant_params[t][0]
        dev = self.device_for(t)
        with torch.no_grad():
            return self._motion_op.forward(self.x.to(dev), p_t.to(dev)), None

    def downstream_grads(self, x_t, grad_x_t, t):
        p_t = self._optimizer.time_variant_params[t][0]
        with torch.no_grad():
            grad_x0 = self._motion_op.adjoint(grad_x_t, p_t.to(grad_x_t.device))
            grad_p = self._motion_op.param_grad(grad_x_t, self.x, p_t, x_t).to(p_t.device)
        self._optimizer.accumulate_grad(t, grads_invariant=[grad_x0], grads_variant=[grad_p])

    def get_opt_vars(self):
        return self.x, torch.stack([p[0].to(self.device) for p in self._optimizer.time_variant_params])

    def evaluate(self, x_gt=None, metric_fn=None):
        _, metrics = super().evaluate(x_gt=x_gt, metric_fn=metric_fn)
        return self.get_opt_vars(), metrics


# The paper calls this method SAMCIRT (Nguyen et al., 2024)
SAMCIRTAlgorithm = MIRTAlgorithm
samcirt = mirt
