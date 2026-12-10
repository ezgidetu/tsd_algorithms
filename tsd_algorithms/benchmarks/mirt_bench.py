"""Benchmarking / diagnostics entry point for MIRT.

Drop-in replacement for tsd_algorithms.mirt that uses BenchMIRTAlgorithm,
which adds per-step motion-gradient statistics on top of the timing
instrumentation already provided by BenchTSDAlgorithm.
"""

import torch

from tsd_algorithms.mirt import MIRTAlgorithm, load_config
from tsd_algorithms.benchmarks.algo_bench import BenchTSDAlgorithm


class BenchMIRTAlgorithm(BenchTSDAlgorithm, MIRTAlgorithm):
    """MIRTAlgorithm with timing and motion-gradient diagnostics.

    MRO: BenchMIRTAlgorithm → BenchTSDAlgorithm → MIRTAlgorithm → TSDAlgorithm

    BenchTSDAlgorithm times _single_gpu_batch, _multi_gpu_batch, and hidden_step.
    BenchMIRTAlgorithm additionally records per-step motion-gradient statistics
    (data / regularizer / total L2 and L∞ norms, variant-regularizer loss,
    temporal RMSE of motion params) in motion_grad_history.
    """

    def __init__(self, A, y, config):
        super().__init__(A, y, config)
        self.motion_grad_history = []
        self._motion_grad_stats = self._new_motion_grad_stats()

    # ---------- gradient statistics helpers ----------

    def _new_motion_grad_stats(self):
        return {"frames": 0,
                "data_l2_sum": 0.0, "reg_l2_sum": 0.0, "total_l2_sum": 0.0,
                "data_linf": 0.0,   "reg_linf": 0.0,   "total_linf": 0.0}

    def _record_motion_grad_stats(self, data_grad, reg_grad, total_grad):
        s = self._motion_grad_stats
        s["frames"] += 1
        s["data_l2_sum"]  += float(torch.linalg.vector_norm(data_grad).detach().cpu())
        s["reg_l2_sum"]   += float(torch.linalg.vector_norm(reg_grad).detach().cpu())
        s["total_l2_sum"] += float(torch.linalg.vector_norm(total_grad).detach().cpu())
        s["data_linf"] = max(s["data_linf"], float(data_grad.abs().max().detach().cpu()))
        s["reg_linf"]  = max(s["reg_linf"],  float(reg_grad.abs().max().detach().cpu()))
        s["total_linf"] = max(s["total_linf"], float(total_grad.abs().max().detach().cpu()))

    def _variant_regularizer_loss(self):
        if self.variant_regularizer is None:
            return 0.0
        return sum(
            float(self.variant_regularizer.loss_phi_t(self._optimizer.time_variant_params[t][0], t, self))
            for t in range(self.T)
        )

    def _motion_temporal_rmse(self):
        if self.T <= 1:
            return 0.0
        params = self.get_opt_vars()[1]
        diff = params[1:] - params[:-1]
        return float(torch.sqrt(torch.mean(diff * diff)).detach().cpu())

    # ---------- backbone overrides ----------

    def downstream_grads(self, x_t, grad_x_t, t):
        # Mirrors MIRTAlgorithm.downstream_grads, splitting the motion gradient
        # into its data and R_Phi (variant regularizer) contributions for the stats.
        dev = grad_x_t.device
        p_t = self._optimizer.time_variant_params[t][0]
        motion_t = p_t.to(dev)
        with torch.no_grad():
            grad_x0   = self._motion_op.adjoint(grad_x_t, motion_t)
            data_grad = self._motion_op.param_grad(grad_x_t, x_t).to(p_t.device)
            if self.variant_regularizer is not None:
                reg_grad = self.variant_regularizer.grad_phi_t(p_t, t, self)
                reg_grad = torch.as_tensor(reg_grad, dtype=data_grad.dtype,
                                             device=data_grad.device).expand_as(data_grad)
            else:
                reg_grad = torch.zeros_like(data_grad)
            total_grad = data_grad + reg_grad
        self._record_motion_grad_stats(data_grad, reg_grad, total_grad)
        self._optimizer.accumulate_grad(t, grads_invariant=[grad_x0], grads_variant=[total_grad])

    def hidden_step(self, state, frame_results):
        out = super().hidden_step(state, frame_results)
        s = self._motion_grad_stats
        frames = max(s["frames"], 1)
        data_l2 = s["data_l2_sum"] / frames
        reg_l2  = s["reg_l2_sum"]  / frames
        total_l2 = s["total_l2_sum"] / frames
        self.motion_grad_history.append({
            "iteration":             len(self.motion_grad_history) + 1,
            "frames":                s["frames"],
            "data_grad_l2_mean":     data_l2,
            "reg_grad_l2_mean":      reg_l2,
            "total_grad_l2_mean":    total_l2,
            "reg_to_data_l2":        reg_l2 / max(data_l2, 1e-12),
            "data_grad_linf":        s["data_linf"],
            "reg_grad_linf":         s["reg_linf"],
            "total_grad_linf":       s["total_linf"],
            "variant_regularizer_loss": self._variant_regularizer_loss(),
            "phi_temporal_rmse":     self._motion_temporal_rmse(),
        })
        self._motion_grad_stats = self._new_motion_grad_stats()
        return out


def mirt_bench(A, y, config_path=None, config=None, x_gt=None, solver=None):
    """Instrumented MIRT entry point — drop-in replacement for mirt().

    Identical to tsd_algorithms.mirt.mirt() but instantiates BenchMIRTAlgorithm
    so that timing hooks and motion-gradient diagnostics are active.

    :param A: ``tomosipo_dynamic.DynamicOperator``
    :param y: ``torch.Tensor`` — GPU or pinned-CPU projection data.
    :param config_path: str, optional — path to YAML config.
    :param config: SimpleNamespace, optional — pre-loaded config.
    :param x_gt: ground truth for evaluation (optional).
    :param solver: existing BenchMIRTAlgorithm to resume (optional).

    :returns:
      - ``(recon, opt_vars, solver)`` when a new solver is created.
      - ``(recon, opt_vars)`` when an existing solver is passed.
    """
    if config is None:
        config = load_config(config_path)

    if not hasattr(config, "device"):
        config.device = (y.device if isinstance(y, torch.Tensor) and y.is_cuda
                         else torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    new_solver = solver is None
    if new_solver:
        solver = BenchMIRTAlgorithm(A, y, config)

    if not getattr(config, "istest", False):
        recon, opt_vars = solver.run(config.n_iter)
        return (recon, opt_vars, solver) if new_solver else (recon, opt_vars)

    metric_fn = getattr(config, "metric_fn", None)
    recon, metrics = solver.evaluate(x_gt=x_gt, metric_fn=metric_fn)
    return (recon, metrics, solver) if new_solver else (recon, metrics)
