"""Benchmarking entry point for TDDIP.

Drop-in replacement for tsd_algorithms.tddip that uses BenchTDDIPAlgorithm
so all timing instrumentation is active.
"""

import importlib
import torch

from tsd_algorithms.tddip import TDDIPAlgorithm, load_config
from tsd_algorithms.benchmarks.algo_bench import BenchTSDAlgorithm


class BenchTDDIPAlgorithm(BenchTSDAlgorithm, TDDIPAlgorithm):
    """TDDIPAlgorithm with timing instrumentation.

    MRO: BenchTDDIPAlgorithm → BenchTSDAlgorithm → TDDIPAlgorithm → TSDAlgorithm

    BenchTSDAlgorithm times _single_gpu_batch, _multi_gpu_batch, and hidden_step.
    TDDIPAlgorithm provides prior_map, downstream_grads, and all other
    algorithm-specific methods.
    """
    pass


def tddip_bench(A, y, config_path=None, config=None, x_gt=None, solver=None):
    """Instrumented TDDIP entry point — drop-in replacement for tddip().

    Identical to tsd_algorithms.tddip.tddip() but instantiates
    BenchTDDIPAlgorithm so that timing hooks are available.

    :param A: ``tomosipo_dynamic.DynamicOperator``
    :param y: ``torch.Tensor`` — GPU or pinned-CPU projection data.
    :param config_path: str, optional — path to YAML config.
    :param config: SimpleNamespace, optional — pre-loaded config.
    :param x_gt: ground truth for evaluation (optional).
    :param solver: existing BenchTDDIPAlgorithm to resume (optional).

    :returns:
      - ``(recon, solver)`` when a new solver is created.
      - ``recon`` when an existing solver is passed.
    """
    if config is None:
        config = load_config(config_path)

    torch.manual_seed(config.seed)
    if not hasattr(config, "device"):
        config.device = y.device if isinstance(y, torch.Tensor) and y.is_cuda else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    model = importlib.import_module(f"tsd_algorithms.models.{config.model.lower()}")

    new_solver = solver is None
    if new_solver:
        solver = BenchTDDIPAlgorithm(A, y, model, config)

    if not getattr(config, "istest", False):
        recon = solver.run(config.n_iter)
        return (recon, solver) if new_solver else recon

    recon, metrics = solver.evaluate(x_gt)
    return (recon, metrics, solver) if new_solver else (recon, metrics)
