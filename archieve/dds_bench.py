"""Benchmarking entry point for DDS.

Instruments the three backbone stages that TSDAlgorithm calls per step:

  prior_map            — diffusion model inference (Tweedie proxy)
  data_consistency_map — Tweedie proxy accumulation + data-loss computation
  hidden_step          — DDIM/DDPM update across all T frames

Timings are stored in ``solver._bench_timings`` as lists of seconds.
prior_map and data_consistency_map produce T entries per step (one per frame);
hidden_step produces 1 entry per step.
"""

import time
from collections import defaultdict

import torch

from tsd_algorithms.dds import DDSAlgorithm, load_config, dict_to_namespace


def _cuda_sync(device):
    if not torch.cuda.is_available():
        return
    dev = torch.device(device)
    if dev.type == "cuda":
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        torch.cuda.synchronize(idx)


class BenchDDSAlgorithm(DDSAlgorithm):
    """DDSAlgorithm with per-stage timing instrumentation.

    When _bench_enabled is False (default, including all worker processes),
    every override is a transparent passthrough with zero overhead.
    Set _bench_enabled = True on the main-process solver before timed steps.
    """

    def __init__(self, A, y, config):
        super().__init__(A, y, config)
        self._bench_enabled = False
        self._bench_timings = defaultdict(list)

    # ---------- instrumented backbone overrides ----------

    def prior_map(self, t, state=None, requires_grad=False):
        if not self._bench_enabled:
            return super().prior_map(t, state, requires_grad)
        t0 = time.perf_counter()
        result = super().prior_map(t, state, requires_grad)
        _cuda_sync(self.device)
        self._bench_timings["prior_map"].append(time.perf_counter() - t0)
        return result

    def data_consistency_map(self, t, x_t, aux_t=None, state=None):
        if not self._bench_enabled:
            return super().data_consistency_map(t, x_t, aux_t, state)
        t0 = time.perf_counter()
        result = super().data_consistency_map(t, x_t, aux_t, state)
        _cuda_sync(self._A.device_for(t))
        self._bench_timings["data_consistency_map"].append(time.perf_counter() - t0)
        return result

    def hidden_step(self, state, frame_results):
        if not self._bench_enabled:
            return super().hidden_step(state, frame_results)
        t0 = time.perf_counter()
        result = super().hidden_step(state, frame_results)
        _cuda_sync(self.device)
        self._bench_timings["hidden_step"].append(time.perf_counter() - t0)
        return result

def dds_bench(A, y, config_path=None, config=None, x_gt=None, solver=None):
    """Instrumented DDS entry point.

    ``config.n_iter`` controls how many DDS sampling steps are advanced.  If it
    is absent, the solver runs all remaining reverse-diffusion steps.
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
        solver = BenchDDSAlgorithm(A, y, config)

    if not getattr(config, "istest", False):
        num_steps = getattr(config, "n_iter", None)
        if num_steps is None:
            num_steps = ((solver.num_sampling_steps - int(solver.frame_clock.min()))
                         * -(-solver.T // solver.B))
        recon, _ = solver.run(num_steps)
        return (recon, solver) if new_solver else recon

    recon, metrics = solver.evaluate(x_gt)
    return (recon, metrics, solver) if new_solver else (recon, metrics)
