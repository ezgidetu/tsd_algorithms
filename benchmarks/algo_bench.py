"""Benchmarking subclasses for TSDAlgorithm.

Provides instrumented versions of the worker function and TSDAlgorithm that
collect per-phase timing data without polluting production code.

Usage
-----
Instantiate BenchMIRTAlgorithm or BenchTDDIPAlgorithm instead of their
production counterparts.  After warmup, set::

    solver._bench_enabled = True
    solver._bench_timings = defaultdict(list)

to start accumulating timings.  Timings are stored as lists of seconds.
"""

import time as _time
from collections import defaultdict

import numpy as np
import torch

from tsd_algorithms.algo import TSDAlgorithm
from tsd_algorithms.parallel import _mp_worker_fn  # noqa: F401 (re-exported)
from tsd_algorithms.optim import TSDOptimizer


# ---------------------------------------------------------------------------
# Instrumented worker function (module-level — must be picklable for spawn)
# ---------------------------------------------------------------------------

def _mp_worker_fn_bench(init_dict, task_q, result_q):
    """
    Instrumented worker — one per GPU.  Mirrors parallel._mp_worker_fn but with
    CUDA-event timing.  Result tuple gains a trailing element:
      (device_id, variant_grads, frame_losses, frame_data, sub_phase_times)

    sub_phase_times is a dict {'prior_map': [...],
    'data_consistency_map': [...]} of per-frame seconds, or None when
    _bench_enabled is False on the algo object.

    Boot and loop live in _worker_loop_bench; this is only the error guard, so
    a crash is reported to main instead of hanging it (mirrors _mp_worker_fn).
    """
    from tsd_algorithms.parallel import _report_worker_error
    try:
        _worker_loop_bench(init_dict, task_q, result_q)
    except Exception:
        _report_worker_error(init_dict, result_q)


def _worker_loop_bench(init_dict, task_q, result_q):
    """Boot this rank, then serve instrumented 'step' tasks until shutdown."""
    import time as _time
    import torch
    import torch.distributed as dist
    from tsd_algorithms.parallel import _variant_grads, _worker_boot

    # Operator/algorithm reconstruction, SHM param sync and NCCL rendezvous are
    # identical to the production worker — shared outright so they cannot drift.
    algo, dev, has_inv, use_nccl = _worker_boot(init_dict)
    device_id = init_dict['device_id']

    # ------------------------------------------------------------------
    # Main loop — one 'step' task per iteration
    # ------------------------------------------------------------------
    while True:
        task = task_q.get()
        if task is None:            # shutdown
            break

        if isinstance(task, tuple) and task[0] == 'collect':
            # Mirrors the 'collect' branch of parallel._worker_loop.
            from tsd_algorithms.parallel import _collect_frames
            result_q.put((device_id, _collect_frames(algo._optimizer, task[1])))
            continue

        if isinstance(task, tuple) and task[0] == 'step':
            # batch_frames = this rank's share of the sampled batch (may repeat
            # a frame under with-replacement sampling; may be empty — the rank
            # then contributes a zero θ-grad but still joins the all-reduce).
            halo, batch_frames = task[1], task[2]
            _t0 = _time.perf_counter()
            algo._optimizer.zero_grad()

            bench = getattr(algo, '_bench_enabled', False)
            _ev = [] if bench else None
            frame_results_local = {}
            frame_losses = {}
            if algo.uses_windowed_batch:
                # Windowed runs untimed through the production chunked path; the
                # per-frame CUDA-event timing below covers the frame-wise path.
                for t_nb, phi_nb in halo.items():
                    algo._optimizer.time_variant_params[t_nb][0].copy_(phi_nb.to(dev))
                state = algo.current_state()
                frame_results_local = algo._windowed_batch(batch_frames, state)
                frame_losses = {t: algo._frame_result_loss(frame_results_local[t])
                                for t in batch_frames}
            else:
                # update_frame inlined so CUDA events can bracket the two maps.
                for t in batch_frames:
                    if bench:
                        e0 = torch.cuda.Event(enable_timing=True)
                        e1 = torch.cuda.Event(enable_timing=True)
                        e2 = torch.cuda.Event(enable_timing=True)
                        e0.record()
                    state = algo.current_state()
                    x_t, aux_t = algo._prior_map_for_frame(t, requires_grad=True, state=state)
                    if bench: e1.record()
                    frame_result = algo.data_consistency_map(t, x_t, aux_t, state)
                    frame_results_local[t] = frame_result
                    frame_losses[t] = algo._frame_result_loss(frame_result)
                    if bench:
                        e2.record()
                        _ev.append((e0, e1, e2))
            torch.cuda.synchronize(dev)
            _t_compute = _time.perf_counter()

            frame_data = {}
            variant_grads = {}
            if not has_inv:
                # Mirrors _mp_worker_fn: no-theta ranks keep their frames and
                # main collects them once via the 'collect' task.
                algo._step_optimizer()
                algo.hidden_step(algo.current_state(), frame_results_local)
            else:
                variant_grads = _variant_grads(algo._optimizer, frame_results_local.keys())
                gflat = algo.get_time_invariant_grad_flat()
                if use_nccl:
                    dist.all_reduce(gflat, op=dist.ReduceOp.SUM)
                algo.set_time_invariant_grad_flat(gflat)
                # Mirrors _mp_worker_fn: every rank adds R_theta locally to the
                # all-reduced gradient, else main's theta drifts from the workers'.
                algo._apply_invariant_regularizer()
                algo._step_optimizer()
                torch.cuda.synchronize(dev)

            sub_phase_times = None
            if bench and _ev:
                sub_phase_times = {
                    'prior_map': [e0.elapsed_time(e1) / 1e3 for e0, e1, e2 in _ev],
                    'data_consistency_map': [e1.elapsed_time(e2) / 1e3 for e0, e1, e2 in _ev],
                }

            _t_prep = _time.perf_counter()
            result_q.put((device_id, variant_grads, frame_losses, frame_data, sub_phase_times))
            print(f"[Worker {device_id}] compute={_t_compute-_t0:.3f}s  "
                  f"prep={_t_prep-_t_compute:.3f}s", flush=True)


# ---------------------------------------------------------------------------
# BenchTSDAlgorithm — instrumented subclass of TSDAlgorithm
# ---------------------------------------------------------------------------

class BenchTSDAlgorithm(TSDAlgorithm):
    """TSDAlgorithm subclass with per-phase timing instrumentation.

    Timing is only accumulated when ``self._bench_enabled`` is True.
    Results are stored in ``self._bench_timings`` (a defaultdict(list)).

    Intended usage::

        solver = BenchMIRTAlgorithm(A, y, config)
        # warmup steps (bench disabled by default)
        solver.run(warmup_steps)

        solver._bench_enabled = True
        solver._bench_timings = defaultdict(list)
        solver.run(timed_steps)

        timings = dict(solver._bench_timings)
    """

    # MultiGPUEngine spawns whatever _worker_fn points at — here the
    # instrumented worker; no need to duplicate _setup_workers anymore.
    _worker_fn = staticmethod(_mp_worker_fn_bench)

    def _dc_split_timed(self, t, x_t, aux_t, state):
        """Run one frame's Γ with separate upstream/downstream CUDA timing.

        Calls data_consistency_map rather than reimplementing its body, so a
        method that augments the frame result keeps that augmentation
        (DDS-video attaches eps here, and its hidden_step needs it).

        The two halves are timed by binding a wrapper over each on the
        instance for the duration of the call.  The wrapper closes over the
        bound method the MRO actually resolves to, so whichever class supplies
        downstream_grads is the one that gets timed, including a bench
        subclass that reimplements it instead of delegating
        (BenchMIRTAlgorithm does exactly that).  Timing inside an override
        would be silently skipped in that case.

        All four events are recorded once up front, so a Γ that never calls
        one of the halves reads as zero for it rather than raising on an
        unrecorded event.  Returns (frame_result, (eu0, eu1), (ed0, ed1)).
        """
        ev = tuple(torch.cuda.Event(enable_timing=True) for _ in range(4))
        for e in ev:
            e.record()

        up_fn, down_fn = self.upstream_grads, self.downstream_grads

        def timed_up(*a, **k):
            ev[0].record()
            out = up_fn(*a, **k)
            ev[1].record()
            return out

        def timed_down(*a, **k):
            ev[2].record()
            out = down_fn(*a, **k)
            ev[3].record()
            return out

        self.upstream_grads   = timed_up      # instance attrs shadow the class
        self.downstream_grads = timed_down
        try:
            frame_result = self.data_consistency_map(t, x_t, aux_t, state)
        finally:
            del self.upstream_grads, self.downstream_grads
        return frame_result, (ev[0], ev[1]), (ev[2], ev[3])

    def _single_gpu_batch(self, t_list):
        """Override: add CUDA event timing around each sub-phase."""
        if ('global' in (self.prior_map_temporal_scope,
                         self.data_consistency_map_temporal_scope)
                or 'windowed' in (self.prior_map_temporal_scope,
                                  self.data_consistency_map_temporal_scope)):
            # Globally- or neighbor-coupled maps run untimed through the
            # production path (global gather / chunked windowed in TSDAlgorithm);
            # the per-frame CUDA-event timing below covers the frame-wise path.
            return super()._single_gpu_batch(t_list)

        bench = getattr(self, '_bench_enabled', False)
        _ev = [] if bench else None
        frame_results = {}

        for t in t_list:
            if not bench:
                state = self.current_state()
                x_t, aux_t = self._prior_map_for_frame(t, requires_grad=True, state=state)
                frame_results[t] = self.data_consistency_map(t, x_t, aux_t, state)
                continue
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            state = self.current_state()
            x_t, aux_t = self._prior_map_for_frame(t, requires_grad=True, state=state)
            e1.record()
            frame_result, up_ev, down_ev = self._dc_split_timed(t, x_t, aux_t, state)
            frame_results[t] = frame_result
            _ev.append((e0, e1, up_ev, down_ev))

        if bench and _ev:
            torch.cuda.synchronize(self.device)
            bt = getattr(self, '_bench_timings', None)
            if bt is not None:
                for e0, e1, (eu0, eu1), (ed0, ed1) in _ev:
                    bt['prior_map'].append(e0.elapsed_time(e1) / 1e3)
                    bt['upstream'].append(eu0.elapsed_time(eu1) / 1e3)
                    bt['downstream'].append(ed0.elapsed_time(ed1) / 1e3)

        self._last_frame_results = frame_results
        self._apply_invariant_regularizer()
        self._opt_vars = self._step_optimizer()
        losses = [self._frame_result_loss(q_t) for q_t in frame_results.values()]
        return sum(losses) / max(1, len(losses))

    def _windowed_batch(self, t_list, state):
        """Override: time Ψ (prior_map) and Γ (data_consistency_map) through the
        chunked windowed path.  Logic mirrors TSDAlgorithm._windowed_batch
        exactly; only CUDA-event timing is added.  Note: Ψ is timed per halo
        frame, so its median×T estimate omits the chunk-boundary regeneration
        overhead (that shows up in the multi-GPU phase1 timing instead).
        """
        if not getattr(self, '_bench_enabled', False):
            return super()._windowed_batch(t_list, state)
        bt = getattr(self, '_bench_timings', None)
        R = self.temporal_radius
        C = max(1, self.temporal_chunk_size)
        order = sorted(t_list)
        frame_results = {}
        psi_ev, up_ev, down_ev = [], [], []
        for i in range(0, len(order), C):
            chunk = order[i:i + C]
            lo, hi = chunk[0], chunk[-1]
            halo = [t for t in range(lo - R, hi + R + 1) if 0 <= t < self.T]
            proxies = {}
            if self.prior_map_temporal_scope != 'frame-wise':
                # Mirrors TSDAlgorithm._windowed_batch: a coupled Ψ scores the
                # chunk in one call and cannot be asked for one frame at a
                # time, so it is timed once per chunk rather than per frame.
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                proxies = self.prior_map(halo, state=state, requires_grad=True)
                e1.record()
                psi_ev.append((e0, e1))
                proxies = {t: (self._move_to_frame_device(x_t, self.device_for(t)), aux_t)
                           for t, (x_t, aux_t) in proxies.items()}
            else:
                for t in halo:
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    proxies[t] = self._prior_map_for_frame(t, requires_grad=True, state=state)
                    e1.record()
                    psi_ev.append((e0, e1))
            for t, (x_t, _) in proxies.items():
                self._x_cache[t] = x_t.detach() if isinstance(x_t, torch.Tensor) else x_t
            for t in chunk:
                x_t, aux_t = proxies[t]
                frame_results[t], eu, ed = self._dc_split_timed(t, x_t, aux_t, state)
                up_ev.append(eu)
                down_ev.append(ed)
            proxies.clear()
            self._x_cache.clear()
        torch.cuda.synchronize(self.device)
        if bt is not None:
            for e0, e1 in psi_ev:
                bt['prior_map'].append(e0.elapsed_time(e1) / 1e3)
            for eu0, eu1 in up_ev:
                bt['upstream'].append(eu0.elapsed_time(eu1) / 1e3)
            for ed0, ed1 in down_ev:
                bt['downstream'].append(ed0.elapsed_time(ed1) / 1e3)
        return frame_results

    def _multi_gpu_batch(self, t_list):
        """Override: one-step SPMD all-reduce, timed.

        phase1 = main's block compute (workers compute concurrently);
        reduce  = queuing the θ-grad all_reduce only, NCCL returns before the
                  transfer runs;  phase2 = waiting for every worker's result,
                  the all_reduce transfer itself, variant-grad gather and main
                  step.
        """
        import torch.distributed as dist
        meta          = self._worker_meta
        frame_lists   = meta['frame_lists']
        worker_frames = meta['worker_frames']
        bench         = getattr(self, '_bench_enabled', False)
        windowed = self.uses_windowed_batch

        # All ranks must join the same all_reduce each step; each computes only
        # its share of the sampled batch (empty share → zero θ-grad contribution).
        active = list(range(len(worker_frames)))

        _t0 = _time.perf_counter()

        # ---- ship each worker its share, compute device-0's share here ----
        for i in active:
            blk = set(worker_frames[i])
            share = [t for t in t_list if t in blk]
            halo = self._halo_for_worker(share) if windowed else {}
            self._worker_task_qs[i].put(('step', halo, share))

        main_g_inv, all_losses, all_frame_data = \
            self._compute_local_block(frame_lists[0], t_list, windowed)
        _t_phase1 = _time.perf_counter()

        # ---- all-reduce θ-grad across all ranks (rank 0 = main) ----
        if self._has_inv:
            gflat = main_g_inv
            if self._use_nccl:
                dist.all_reduce(gflat, op=dist.ReduceOp.SUM)
            self.set_time_invariant_grad_flat(gflat)
        _t_reduce = _time.perf_counter()

        # ---- collect workers' variant grads / losses / DDS frame_data ----
        all_vgrads = {}
        for i in active:
            _, variant_grads, frame_losses, frame_data, sub_phase_times = \
                self._await_result(i)
            all_losses.update(frame_losses)
            all_vgrads.update(variant_grads)
            all_frame_data.update(frame_data)
            if sub_phase_times is not None and bench:
                bt = getattr(self, '_bench_timings', None)
                if bt is not None:
                    for key, vals in sub_phase_times.items():
                        bt[key].extend(vals)

        self._fold_worker_results(t_list, all_vgrads, all_losses, all_frame_data)

        if self._has_inv:
            self._apply_invariant_regularizer()
            self._opt_vars = self._step_optimizer()
        _t_phase2 = _time.perf_counter()

        print(f"[Main] phase1={_t_phase1-_t0:.3f}s  "
              f"reduce={_t_reduce-_t_phase1:.3f}s  "
              f"phase2={_t_phase2-_t_reduce:.3f}s  "
              f"total={_t_phase2-_t0:.3f}s", flush=True)

        if bench:
            bt = getattr(self, '_bench_timings', None)
            if bt is not None:
                bt['phase1'].append(_t_phase1 - _t0)
                bt['reduce'].append(_t_reduce - _t_phase1)
                bt['phase2'].append(_t_phase2 - _t_reduce)

        return float(np.mean([all_losses[t] for t in t_list]))

    def hidden_step(self, state, frame_results):
        """Override: time the hidden state transition with CUDA sync."""
        bench = getattr(self, '_bench_enabled', False)
        if bench:
            _bt = _time.perf_counter()
        out = super().hidden_step(state, frame_results)
        if bench:
            torch.cuda.synchronize(self.device)
            bt = getattr(self, '_bench_timings', None)
            if bt is not None:
                bt['hidden_step'].append(_time.perf_counter() - _bt)
        return out

    def _step_optimizer(self):
        """Override: time the optimizer's update, Γ's second half.

        Timed for every method rather than only where it happens to be
        expensive.  A gradient rule spends one fused add here and a proximal
        rule spends a whole inner solve, and the bar is what makes that
        visible side by side.  Overriding the backbone's seam catches every
        path, including the windowed one that runs through the production
        _single_gpu_batch.
        """
        bench = getattr(self, '_bench_enabled', False)
        if bench:
            _bt = _time.perf_counter()
        out = super()._step_optimizer()
        if bench:
            torch.cuda.synchronize(self.device)
            bt = getattr(self, '_bench_timings', None)
            if bt is not None:
                bt['optimizer_step'].append(_time.perf_counter() - _bt)
        return out
