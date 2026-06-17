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
    CUDA-event timing.  Result tuple gains a 6th element:
      (device_id, grad_x_send_buf, variant_grads, frame_losses, frame_data,
       sub_phase_times)

    sub_phase_times is a dict {'prior_map': [...],
    'data_consistency_map': [...]} of per-frame seconds, or None when
    _bench_enabled is False on the algo object.
    """
    import sys
    sys.path.insert(0, init_dict['project_root'])

    import time as _time
    import importlib
    import torch
    import numpy as np
    from multiprocessing.shared_memory import SharedMemory
    from types import SimpleNamespace
    from tomosipo_dynamic.DynamicOperator import dynamicoperator
    from tsd_algorithms.parallel import _instantiate_algo

    device_id   = init_dict['device_id']
    my_frames   = init_dict['my_frames']
    A_kwargs    = init_dict['A_init_args']
    inv_numel   = init_dict['inv_numel']
    var_numel   = init_dict['var_numel']
    h_numel     = init_dict['h_numel']
    y_shape     = tuple(init_dict['y_shape'])
    no_inv      = (inv_numel == 0)          # True for DDS / CG-based algorithms

    # --- attach to one-time init shared memory ---
    y_shm   = SharedMemory(name=init_dict['y_shm_name'])
    inv_shm = SharedMemory(name=init_dict['inv_shm_name'])
    var_shm = SharedMemory(name=init_dict['var_shm_name'])
    h_shm   = SharedMemory(name=init_dict['h_shm_name'])

    y_arr   = np.ndarray(y_shape,              dtype=np.float32, buffer=y_shm.buf)
    inv_arr = np.ndarray((inv_numel,),         dtype=np.float32, buffer=inv_shm.buf)
    var_arr = np.ndarray((max(var_numel, 1),), dtype=np.float32, buffer=var_shm.buf)
    h_arr   = np.ndarray((max(h_numel, 1),),   dtype=np.float32, buffer=h_shm.buf)

    # --- reconstruct operator and algorithm on this GPU ---
    dev = torch.device(f'cuda:{device_id}')
    A_worker = dynamicoperator(**A_kwargs, devices=[device_id])

    y_np = np.array(y_arr, dtype=np.float32)
    y_tensor = torch.from_numpy(y_np).pin_memory()

    config_worker = SimpleNamespace(**init_dict['config_dict'])
    config_worker.device      = dev
    config_worker.gpu_num     = device_id   # needed by TSDAlgorithm.__init__
    config_worker.istest      = False
    config_worker.batch_size  = A_worker.num_bins   # global T, not local slice
    config_worker.save_period = 10_000_000

    mod      = importlib.import_module(init_dict['algo_cls_module'])
    algo_cls = getattr(mod, init_dict['algo_cls_name'])
    algo     = _instantiate_algo(algo_cls, A_worker, y_tensor, config_worker)

    # ------------------------------------------------------------------
    # One-time init: sync invariant params and variant tensors from SHM → GPU.
    # ------------------------------------------------------------------
    inv_cpu = torch.from_numpy(np.array(inv_arr, dtype=np.float32))
    algo.set_time_invariant_params_flat(inv_cpu.to(dev))
    torch.cuda.synchronize(dev)

    if var_numel > 0:
        var_cpu = torch.from_numpy(np.array(var_arr[:var_numel], dtype=np.float32))
        algo.set_time_variant_params_flat(var_cpu)
        torch.cuda.synchronize(dev)

    # Sync initial hidden state h_t (e.g. DDS noisy states) once; thereafter the
    # worker advances its own frames' h_t locally via hidden_step.
    if h_numel > 0:
        h_cpu = torch.from_numpy(np.array(h_arr[:h_numel], dtype=np.float32))
        algo.set_hidden_state_flat(h_cpu)

    # Release SHM handles (init data fully consumed; main owns/unlinks them)
    for shm in (y_shm, inv_shm, var_shm, h_shm):
        shm.close()

    # Persistent GPU send buffer for Phase 1 gradient IPC.
    grad_x_send_buf = torch.zeros(inv_numel, device=dev, dtype=torch.float32)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    while True:
        task = task_q.get()
        if task is None:            # shutdown
            break

        # ---- Phase 1: compute gradients --------------------------------
        if isinstance(task, tuple) and task[0] == 'compute':
            halo = task[1]
            _t0 = _time.perf_counter()
            algo._optimizer.zero_grad()

            bench = getattr(algo, '_bench_enabled', False)
            _ev = [] if bench else None
            frame_results_local = {}
            frame_losses = {}
            if algo.data_consistency_map_temporal_scope == 'windowed':
                # Windowed runs untimed through the production chunked path; the
                # per-frame CUDA-event timing below covers the frame-wise path.
                for t_nb, phi_nb in halo.items():
                    algo._optimizer.time_variant_params[t_nb][0].copy_(phi_nb.to(dev))
                state = algo.current_state()
                frame_results_local = algo._windowed_batch(my_frames, state)
                frame_losses = {t: algo._frame_result_loss(frame_results_local[t])
                                for t in my_frames}
            else:
                # update_frame inlined so CUDA events can bracket the two maps.
                for t in my_frames:
                    if bench:
                        e0 = torch.cuda.Event(enable_timing=True)
                        e1 = torch.cuda.Event(enable_timing=True)
                        e2 = torch.cuda.Event(enable_timing=True)
                        e0.record()
                    state = algo.current_state()
                    x_t, aux_t = algo._prior_map_for_frame(t, requires_grad=True, state=state)
                    if bench: e1.record()
                    frame_result = algo.data_consistency_map(t, x_t, aux_t, state)
                    if algo.data_consistency_map_temporal_scope != 'frame-wise':
                        algo._x_cache[t] = x_t.detach() if isinstance(x_t, torch.Tensor) else x_t
                    frame_results_local[t] = frame_result
                    frame_losses[t] = algo._frame_result_loss(frame_result)
                    if bench:
                        e2.record()
                        _ev.append((e0, e1, e2))

            # Synchronize before reading gradients.
            torch.cuda.synchronize(dev)
            _t_compute = _time.perf_counter()

            if not no_inv:
                g_flat = algo.get_time_invariant_grad_flat()
                grad_x_send_buf.copy_(g_flat)
                del g_flat
            inv_grad_to_send = grad_x_send_buf if not no_inv else None

            variant_grads = {}
            if algo._optimizer.time_variant_grads:
                for t in my_frames:
                    g_var = algo._optimizer.time_variant_grads[t]
                    if g_var is not None and len(g_var) > 0 and g_var[0] is not None:
                        variant_grads[t] = g_var[0].detach().cpu()
                    else:
                        variant_grads[t] = None

            frame_data = {}
            if no_inv:
                algo._optimizer.step()
                for t in my_frames:
                    x_tilde = algo._optimizer.time_variant_params[t][0].detach().cpu().clone()
                    eps = None
                    fr = frame_results_local.get(t)
                    if isinstance(fr, dict):
                        eps_t = fr.get("eps")
                        if eps_t is not None:
                            eps = (eps_t.detach().cpu().clone()
                                   if isinstance(eps_t, torch.Tensor) else eps_t)
                    frame_data[t] = (x_tilde, eps)
                algo.hidden_step(algo.current_state(), frame_results_local)

            sub_phase_times = None
            if bench and _ev:
                sub_phase_times = {
                    'prior_map': [e0.elapsed_time(e1) / 1e3 for e0, e1, e2 in _ev],
                    'data_consistency_map': [e1.elapsed_time(e2) / 1e3 for e0, e1, e2 in _ev],
                }

            _t_prep = _time.perf_counter()
            result_q.put((device_id, inv_grad_to_send, variant_grads, frame_losses, frame_data, sub_phase_times))
            _t_put = _time.perf_counter()
            print(f"[Worker {device_id}] compute={_t_compute-_t0:.3f}s  "
                  f"prep={_t_prep-_t_compute:.3f}s  put={_t_put-_t_prep:.3f}s", flush=True)

        # ---- Phase 2: apply total gradient update ----------------------
        elif isinstance(task, tuple) and task[0] == 'apply':
            _t0 = _time.perf_counter()
            _, total_grad_ipc = task

            if total_grad_ipc is not None:
                total_grad_local = total_grad_ipc.to(dev)
                torch.cuda.synchronize(dev)
                _t_h2d = _time.perf_counter()

                algo.set_time_invariant_grad_flat(total_grad_local)
                algo._optimizer.step()
                torch.cuda.synchronize(dev)
                _t_step = _time.perf_counter()

                algo._optimizer.time_invariant_grads[0] = None
                del total_grad_local, total_grad_ipc

                print(f"[Worker {device_id}] p2p={_t_h2d-_t0:.3f}s  "
                      f"hidden_step={_t_step-_t_h2d:.3f}s", flush=True)
            result_q.put(device_id)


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

    # MultiGPUMixin spawns whatever _worker_fn points at — here the
    # instrumented worker; no need to duplicate _setup_workers anymore.
    _worker_fn = staticmethod(_mp_worker_fn_bench)

    def _dc_split_timed(self, t, x_t, aux_t, state):
        """Run one frame's Γ with separate upstream/downstream CUDA timing.

        Mirrors TSDAlgorithm.data_consistency_map's default frame-wise body
        (upstream_grads → downstream_grads → loss) so the breakdown can show the
        likelihood gradient (upstream) vs. the gradient routing (downstream)
        separately.  Returns (frame_result, (eu0, eu1), (ed0, ed1)).
        """
        eu0 = torch.cuda.Event(enable_timing=True)
        eu1 = torch.cuda.Event(enable_timing=True)
        eu0.record()
        pred_t, grad_x_t = self.upstream_grads(x_t, t)
        eu1.record()
        ed0 = torch.cuda.Event(enable_timing=True)
        ed1 = torch.cuda.Event(enable_timing=True)
        ed0.record()
        self.downstream_grads(x_t, grad_x_t, t)
        ed1.record()
        return {"loss": self.data_loss(pred_t, t)}, (eu0, eu1), (ed0, ed1)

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
        self._apply_invariant_prior()
        self._opt_vars = self._optimizer.step()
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
        """Override: time phase1/reduce/phase2; main doubles as device-0 worker."""
        meta          = self._worker_meta
        frame_lists   = meta['frame_lists']
        worker_frames = meta['worker_frames']
        bench         = getattr(self, '_bench_enabled', False)
        windowed = self.data_consistency_map_temporal_scope == 'windowed'

        # Worker lists are aligned with frame_lists[1:].
        active = [i for i, frames in enumerate(worker_frames)
                  if any(t in t_list for t in frames)]

        _t0 = _time.perf_counter()

        # ---- Phase 1: kick off workers, then compute device-0's block here ----
        for i in active:
            halo = self._halo_for_worker(worker_frames[i]) if windowed else {}
            self._worker_task_qs[i].put(('compute', halo))

        main_g_inv, all_losses, _main_fr, all_frame_data = \
            self._compute_local_block(frame_lists[0], t_list, windowed)

        worker_results = [self._worker_result_qs[i].get() for i in active]
        _t_phase1 = _time.perf_counter()

        # ---- Reduce θ-grad: device-0 (local) + every worker ----
        all_vgrads = {}
        total_grad = main_g_inv
        for (_, g_inv_gpu, variant_grads, frame_losses, frame_data, sub_phase_times) in worker_results:
            all_losses.update(frame_losses)
            all_vgrads.update(variant_grads)
            all_frame_data.update(frame_data)
            if g_inv_gpu is not None:
                g = g_inv_gpu.to(self.device, copy=True)
                total_grad = g if total_grad is None else total_grad.add_(g)
            if sub_phase_times is not None and bench:
                bt = getattr(self, '_bench_timings', None)
                if bt is not None:
                    for key, vals in sub_phase_times.items():
                        bt[key].extend(vals)
        del worker_results
        _t_reduce = _time.perf_counter()

        if total_grad is not None:
            self.set_time_invariant_grad_flat(total_grad)
        if self._optimizer.time_variant_grads and not all_frame_data:
            for t, g_cpu in all_vgrads.items():
                if g_cpu is not None:
                    self._optimizer.time_variant_grads[t] = [g_cpu.to(self.device)]

        self._last_frame_results = {t: {"loss": all_losses[t]} for t in t_list}
        for t, (x_tilde_cpu, eps_cpu) in all_frame_data.items():
            self._optimizer.time_variant_params[t][0].copy_(
                x_tilde_cpu.to(self._optimizer.time_variant_params[t][0].device,
                               non_blocking=True)
            )
            if t in self._last_frame_results:
                self._last_frame_results[t]["eps"] = (
                    eps_cpu.to(self.device, non_blocking=True)
                    if isinstance(eps_cpu, torch.Tensor) else eps_cpu
                )
        _t_prep = _time.perf_counter()

        # ---- Phase 2: broadcast total θ-grad; workers apply + step ----
        for i in active:
            self._worker_task_qs[i].put(('apply', total_grad))
        for i in active:
            self._worker_result_qs[i].get()
        _t_phase2 = _time.perf_counter()

        print(f"[Main] phase1={_t_phase1-_t0:.3f}s  "
              f"reduce={_t_reduce-_t_phase1:.3f}s  "
              f"prep={_t_prep-_t_reduce:.3f}s  "
              f"phase2={_t_phase2-_t_prep:.3f}s  "
              f"total={_t_phase2-_t0:.3f}s", flush=True)

        if bench:
            bt = getattr(self, '_bench_timings', None)
            if bt is not None:
                bt['phase1'].append(_t_phase1 - _t0)
                bt['reduce'].append(_t_reduce - _t_phase1)
                bt['phase2'].append(_t_phase2 - _t_prep)

        if self._has_inv:
            self._apply_invariant_prior()
            self._opt_vars = self._optimizer.step()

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
