"""Benchmarking entry point for DDS with a video prior.

Drop-in replacement for tsd_algorithms.dds_video that uses
BenchDDSVideoAlgorithm, so the breakdown comes from the same instrumentation
MIRT and TD-DIP use instead of wrapping the production solver from outside.

BenchTSDAlgorithm already times every stage this method has:

  prior_map       Ψ, one model call per clip, timed in _windowed_batch
  upstream        Γ_up, the likelihood gradient, per frame
  downstream      Γ_down, the routing, per frame and trivial here
  optimizer_step  Γ's update half, the M-step CG solve, once per step
  hidden_step     H, the DDIM transition

so this module only has to pick the right MRO and mirror dds_video()'s entry
point. Timings land in solver._bench_timings as lists of seconds.

The windowed path is the one that runs: the prior is a clip model, so
prior_map_temporal_scope is 'windowed' and the sweep goes through
_windowed_batch rather than the frame-wise loop.
"""

import torch

from tsd_algorithms.dds_video import (
    DDSVideoAlgorithm,
    dict_to_namespace,
    load_config,
)
from tsd_algorithms.benchmarks.algo_bench import BenchTSDAlgorithm


class BenchDDSVideoAlgorithm(BenchTSDAlgorithm, DDSVideoAlgorithm):
    """DDSVideoAlgorithm with the shared timing instrumentation.

    MRO: BenchDDSVideoAlgorithm → BenchTSDAlgorithm → DDSVideoAlgorithm
         → TSDAlgorithm

    Every override lives in BenchTSDAlgorithm, so there is nothing method
    specific to add here.  Timing stays off until _bench_enabled is set, which
    keeps the worker processes and the warm-up steps uninstrumented.
    """

    def __init__(self, A, y, config):
        super().__init__(A, y, config)
        self._bench_enabled = False


def dds_video_bench(A, y, config_path=None, config=None, x_gt=None, solver=None):
    """Instrumented dds_video entry point.

    Mirrors tsd_algorithms.dds_video.dds_video, only the solver class differs.
    """
    if config is None:
        config = load_config(config_path)
    elif isinstance(config, dict):
        config = dict_to_namespace(config)

    torch.manual_seed(config.seed)
    if not hasattr(config, "device"):
        config.device = torch.device(
            f"cuda:{getattr(config, 'gpu_num', 0)}" if torch.cuda.is_available() else "cpu"
        )

    new_solver = solver is None
    if new_solver:
        solver = BenchDDSVideoAlgorithm(A, y, config)

    if not getattr(config, "istest", False):
        recon, _ = solver.run(solver.num_sampling_steps * -(-solver.T // solver.B))
        return (recon, solver) if new_solver else recon

    recon, metrics = solver.evaluate(x_gt)
    return (recon, metrics, solver) if new_solver else (recon, metrics)
