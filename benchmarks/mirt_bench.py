"""Benchmarking entry point for MIRT.

Drop-in replacement for tsd_algorithms.mirt that uses BenchMIRTAlgorithm
so all timing instrumentation is active.
"""

import torch

from tsd_algorithms.mirt import MIRTAlgorithm, load_config
from tsd_algorithms.benchmarks.algo_bench import BenchTSDAlgorithm


class BenchMIRTAlgorithm(BenchTSDAlgorithm, MIRTAlgorithm):
    """MIRTAlgorithm with timing instrumentation.

    MRO: BenchMIRTAlgorithm → BenchTSDAlgorithm → MIRTAlgorithm → TSDAlgorithm
    BenchTSDAlgorithm overrides _single_gpu_batch, _multi_gpu_batch, _optimizer_step,
    and _setup_workers; MIRTAlgorithm provides generate_xt, backward_downstream_grad,
    and all other algorithm-specific methods.
    """
    pass


def mirt_bench(A, y, config_path=None, config=None, x_gt=None, solver=None):
    """Instrumented MIRT entry point — drop-in replacement for mirt().

    Identical to tsd_algorithms.mirt.mirt() but instantiates
    BenchMIRTAlgorithm so that timing hooks are available.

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
        if isinstance(y, torch.Tensor) and y.is_cuda:
            config.device = y.device
        else:
            config.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )

    new_solver = solver is None
    if new_solver:
        solver = BenchMIRTAlgorithm(A, y, config)

    if not getattr(config, "istest", False):
        recon, opt_vars = solver.run(config.n_iter)
        return (recon, opt_vars, solver) if new_solver else (recon, opt_vars)
    else:
        metric_fn = getattr(config, "metric_fn", None)
        recon, metrics = solver.evaluate(x_gt=x_gt, metric_fn=metric_fn)
        return (recon, metrics, solver) if new_solver else (recon, metrics)
