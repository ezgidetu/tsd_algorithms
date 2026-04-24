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
import torch.multiprocessing as _mp

from tsd_algorithms.algo import TSDAlgorithm, _mp_worker_fn  # noqa: F401 (re-exported)
from tsd_algorithms.prior import TemporalPrior
from tsd_algorithms.optim import TSDOptimizer


# ---------------------------------------------------------------------------
# Instrumented worker function (module-level — must be picklable for spawn)
# ---------------------------------------------------------------------------

def _mp_worker_fn_bench(init_dict, task_q, result_q):
    """
    Instrumented worker — one per GPU.  Identical to _mp_worker_fn but with
    CUDA-event timing.  Result tuple is 5 elements:
      (device_id, grad_x_send_buf, variant_grads, frame_losses, sub_phase_times)

    sub_phase_times is a dict {'generate_xt': [...], 'upstream': [...],
    'downstream': [...]} of per-frame seconds, or None when _bench_enabled
    is False on the algo object.
    """
    import sys
    sys.path.insert(0, init_dict['project_root'])

    import time as _time
    import torch
    import numpy as np
    import importlib
    from multiprocessing.shared_memory import SharedMemory
    from types import SimpleNamespace
    from tomosipo_dynamic.DynamicOperator import dynamicoperator
    from tsd_algorithms.prior import TemporalPrior

    device_id   = init_dict['device_id']
    my_frames   = init_dict['my_frames']
    A_kwargs    = init_dict['A_init_args']
    inv_numel   = init_dict['inv_numel']
    var_numel   = init_dict['var_numel']
    y_shape     = tuple(init_dict['y_shape'])

    # --- attach to one-time init shared memory ---
    y_shm   = SharedMemory(name=init_dict['y_shm_name'])
    inv_shm = SharedMemory(name=init_dict['inv_shm_name'])
    var_shm = SharedMemory(name=init_dict['var_shm_name'])

    y_arr   = np.ndarray(y_shape,              dtype=np.float32, buffer=y_shm.buf)
    inv_arr = np.ndarray((inv_numel,),         dtype=np.float32, buffer=inv_shm.buf)
    var_arr = np.ndarray((max(var_numel, 1),), dtype=np.float32, buffer=var_shm.buf)

    # --- reconstruct operator and algorithm on this GPU ---
    dev = torch.device(f'cuda:{device_id}')
    A_worker = dynamicoperator(**A_kwargs, devices=[device_id])

    y_np = np.array(y_arr, dtype=np.float32)
    y_tensor = torch.from_numpy(y_np).pin_memory()

    config_worker = SimpleNamespace(**init_dict['config_dict'])
    config_worker.device      = dev
    config_worker.gpu_num     = device_id
    config_worker.istest      = False
    config_worker.batch_size  = A_worker.num_bins
    config_worker.save_period = 10_000_000

    mod      = importlib.import_module(init_dict['algo_cls_module'])
    algo_cls = getattr(mod, init_dict['algo_cls_name'])

    import inspect as _inspect
    _init_params = list(_inspect.signature(algo_cls.__init__).parameters)
    if 'model' in _init_params:
        _model_name = getattr(config_worker, 'model', None)
        if _model_name is None:
            raise RuntimeError(
                f"{algo_cls.__name__}.__init__ requires 'model' but "
                "'config.model' is not set in config_dict"
            )
        _model_mod = importlib.import_module(
            f"tsd_algorithms.models.{_model_name.lower()}"
        )
        algo = algo_cls(A_worker, y_tensor, _model_mod, config_worker)
    else:
        algo = algo_cls(A_worker, y_tensor, config_worker)

    # One-time init: sync params from SHM → GPU
    inv_cpu = torch.from_numpy(np.array(inv_arr, dtype=np.float32))
    algo.set_time_invariant_params_flat(inv_cpu.to(dev))
    torch.cuda.synchronize(dev)

    if var_numel > 0:
        var_cpu = torch.from_numpy(np.array(var_arr[:var_numel], dtype=np.float32))
        algo.set_time_variant_params_flat(var_cpu)
        torch.cuda.synchronize(dev)

    for shm in (y_shm, inv_shm, var_shm):
        shm.close()

    grad_x_send_buf = torch.zeros(inv_numel, device=dev, dtype=torch.float32)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    while True:
        task = task_q.get()
        if task is None:
            break

        # ---- Phase 1: compute gradients --------------------------------
        if task == 'compute':
            _t0 = _time.perf_counter()
            algo._optimizer.zero_grad()

            bench = getattr(algo, '_bench_enabled', False)
            _ev = [] if bench else None
            frame_losses = {}
            for t in my_frames:
                if bench:
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e2 = torch.cuda.Event(enable_timing=True)
                    e3 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                x_t = algo._generate_xt_for_frame(t, requires_grad=True)
                if bench: e1.record()
                pred_t, grad_x_t = algo.backward_upstream_grad(x_t, t)
                if bench: e2.record()
                algo.backward_downstream_grad(x_t, grad_x_t, t)
                if isinstance(algo.prior, TemporalPrior):
                    algo._x_cache[t] = x_t.detach() if isinstance(x_t, torch.Tensor) else x_t
                frame_losses[t] = algo.data_loss(pred_t, t)
                if bench:
                    e3.record()
                    _ev.append((e0, e1, e2, e3))

            torch.cuda.synchronize(dev)
            _t_compute = _time.perf_counter()

            g_flat = algo.get_time_invariant_grad_flat()
            grad_x_send_buf.copy_(g_flat)
            del g_flat
            algo._optimizer.zero_grad(set_to_none=True)

            variant_grads = {}
            if algo._optimizer.time_variant_grads:
                for t in my_frames:
                    g_var = algo._optimizer.time_variant_grads[t]
                    if g_var is not None and len(g_var) > 0 and g_var[0] is not None:
                        variant_grads[t] = g_var[0].detach().cpu()
                    else:
                        variant_grads[t] = None

            sub_phase_times = None
            if bench and _ev:
                sub_phase_times = {
                    'generate_xt': [e0.elapsed_time(e1) / 1e3 for e0, e1, e2, e3 in _ev],
                    'upstream':    [e1.elapsed_time(e2) / 1e3 for e0, e1, e2, e3 in _ev],
                    'downstream':  [e2.elapsed_time(e3) / 1e3 for e0, e1, e2, e3 in _ev],
                }

            _t_prep = _time.perf_counter()
            result_q.put((device_id, grad_x_send_buf, variant_grads, frame_losses, sub_phase_times))
            _t_put = _time.perf_counter()
            print(f"[Worker {device_id}] compute={_t_compute-_t0:.3f}s  "
                  f"prep={_t_prep-_t_compute:.3f}s  put={_t_put-_t_prep:.3f}s", flush=True)

        # ---- Phase 2: apply total gradient update ----------------------
        elif isinstance(task, tuple) and task[0] == 'apply':
            _t0 = _time.perf_counter()
            _, total_grad_ipc = task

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
                  f"opt_step={_t_step-_t_h2d:.3f}s", flush=True)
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

    def _single_gpu_batch(self, t_list):
        """Override: add CUDA event timing around each sub-phase."""
        bench = getattr(self, '_bench_enabled', False)
        _ev = [] if bench else None
        losses = {}
        for t in t_list:
            if bench:
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e2 = torch.cuda.Event(enable_timing=True)
                e3 = torch.cuda.Event(enable_timing=True)
                e0.record()
            x_t = self._generate_xt_for_frame(t, requires_grad=True)
            if bench: e1.record()
            pred_t, grad_x_t = self.backward_upstream_grad(x_t, t)
            if bench: e2.record()
            self.backward_downstream_grad(x_t, grad_x_t, t)
            if isinstance(self.prior, TemporalPrior):
                self._x_cache[t] = x_t.detach() if isinstance(x_t, torch.Tensor) else x_t
            losses[t] = self.data_loss(pred_t, t)
            if bench:
                e3.record()
                _ev.append((e0, e1, e2, e3))

        if bench and _ev:
            torch.cuda.synchronize(self.device)
            bt = getattr(self, '_bench_timings', None)
            if bt is not None:
                for e0, e1, e2, e3 in _ev:
                    bt['generate_xt'].append(e0.elapsed_time(e1) / 1e3)
                    bt['upstream'].append(e1.elapsed_time(e2) / 1e3)
                    bt['downstream'].append(e2.elapsed_time(e3) / 1e3)
        return sum(losses.values()) / max(1, len(t_list))

    def _multi_gpu_batch(self, t_list):
        """Override: add phase1/reduce/phase2 timing and print [Main] summary."""
        meta        = self._worker_meta
        frame_lists = meta['frame_lists']
        bench       = getattr(self, '_bench_enabled', False)

        active_workers = set()
        for w, frames in enumerate(frame_lists):
            if any(t in t_list for t in frames):
                active_workers.add(w)

        _t0 = _time.perf_counter()

        inv_params  = self._optimizer.time_invariant_params
        inv_numels  = self._inv_param_numels
        inv_shapes  = self._inv_param_shapes

        # Async D2H: GPU → pre-pinned CPU buffer (non-blocking on current stream)
        offset = 0
        for p, n in zip(inv_params, inv_numels):
            self._inv_backup_pinned[offset:offset + n].copy_(p.data.view(-1),
                                                             non_blocking=True)
            offset += n
        for p in inv_params:
            p.data = torch.empty(0, device='cpu')

        for w in active_workers:
            self._worker_task_qs[w].put('compute')

        # Collect results — each is a 5-tuple including sub_phase_times
        worker_results = []
        for w in sorted(active_workers):
            worker_results.append(self._worker_result_qs[w].get())

        _t_phase1 = _time.perf_counter()

        # Launch async H2D restore on dedicated stream (overlaps with reduce)
        with torch.cuda.stream(self._inv_restore_stream):
            inv_restored_flat = self._inv_backup_pinned.to(self.device,
                                                           non_blocking=True)

        all_losses = {}
        all_vgrads = {}
        grads_to_reduce = []
        for (_, g_inv_gpu, variant_grads, frame_losses, sub_phase_times) in worker_results:
            all_losses.update(frame_losses)
            all_vgrads.update(variant_grads)
            if g_inv_gpu is not None:
                grads_to_reduce.append(g_inv_gpu)
            if sub_phase_times is not None and bench:
                bt = getattr(self, '_bench_timings', None)
                if bt is not None:
                    for key, vals in sub_phase_times.items():
                        bt[key].extend(vals)
        del worker_results

        n_grads   = len(grads_to_reduce)
        peak_mb   = (n_grads * meta['inv_numel'] * 4) / (1024 ** 2)
        concurrent = peak_mb <= 512.0

        if concurrent and n_grads > 1:
            streams = [torch.cuda.Stream(device=self.device) for _ in range(n_grads)]
            copies  = []
            for stream, g_ipc in zip(streams, grads_to_reduce):
                with torch.cuda.stream(stream):
                    copies.append(g_ipc.to(self.device, copy=True))
            for s in streams:
                torch.cuda.current_stream(self.device).wait_stream(s)
            total_grad = copies[0]
            for c in copies[1:]:
                total_grad.add_(c)
                del c
        else:
            total_grad = None
            for g_ipc in grads_to_reduce:
                g = g_ipc.to(self.device, copy=True)
                if total_grad is None:
                    total_grad = g
                else:
                    total_grad.add_(g)
                    del g

        _t_reduce = _time.perf_counter()

        # Wait for async H2D restore, then assign params back.
        torch.cuda.current_stream(self.device).wait_stream(self._inv_restore_stream)
        offset = 0
        for p, shape, n in zip(inv_params, inv_shapes, inv_numels):
            p.data = inv_restored_flat[offset:offset + n].view(shape)
            offset += n
        del inv_restored_flat

        if total_grad is not None:
            self.set_time_invariant_grad_flat(total_grad)
        if self._optimizer.time_variant_grads:
            for t, g_cpu in all_vgrads.items():
                if g_cpu is not None:
                    self._optimizer.time_variant_grads[t] = [g_cpu.to(self.device)]

        _t_prep = _time.perf_counter()

        for w in active_workers:
            self._worker_task_qs[w].put(('apply', total_grad))
        for w in active_workers:
            self._worker_result_qs[w].get()

        del grads_to_reduce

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

        avg_loss = float(np.mean([all_losses[t] for t in t_list]))
        return avg_loss

    def _optimizer_step(self):
        """Override: time the optimizer step with CUDA sync."""
        bench = getattr(self, '_bench_enabled', False)
        if bench:
            _bt = _time.perf_counter()
        self._opt_vars = self._optimizer.step()
        if bench:
            torch.cuda.synchronize(self.device)
            bt = getattr(self, '_bench_timings', None)
            if bt is not None:
                bt['optim_step'].append(_time.perf_counter() - _bt)

    def _setup_workers(self):
        """Override: spawn _mp_worker_fn_bench instead of _mp_worker_fn."""
        from multiprocessing.shared_memory import SharedMemory as _SharedMemory
        import os
        import pickle as _pickle

        ctx = _mp.get_context('spawn')

        n_gpus    = len(self._A._devices)
        T         = self._A.num_bins

        inv_flat  = self.get_time_invariant_params_flat()
        inv_numel = inv_flat.numel()

        var_flat  = self.get_time_variant_params_flat()
        var_numel = var_flat.numel() if var_flat is not None else 0

        y_cpu = self._y if isinstance(self._y, torch.Tensor) else torch.as_tensor(self._y)
        if y_cpu.is_cuda:
            y_cpu = y_cpu.cpu()
        y_np    = np.array(y_cpu, dtype=np.float32)
        y_shape = tuple(y_np.shape)
        y_numel = int(y_np.size)

        def _alloc(numel):
            shm = _SharedMemory(create=True, size=max(int(numel * 4), 1))
            self._shm_blocks.append(shm)
            return shm

        inv_shm = _alloc(inv_numel)
        var_shm = _alloc(max(var_numel, 1))
        y_shm   = _alloc(y_numel)

        inv_arr = np.ndarray((inv_numel,),         dtype=np.float32, buffer=inv_shm.buf)
        var_arr = np.ndarray((max(var_numel, 1),), dtype=np.float32, buffer=var_shm.buf)
        y_arr   = np.ndarray(y_shape,              dtype=np.float32, buffer=y_shm.buf)

        inv_arr[:] = inv_flat.detach().cpu().numpy()
        if var_flat is not None:
            var_arr[:var_numel] = var_flat.numpy()
        y_arr[:] = y_np

        config_dict = {}
        cfg = self._config
        for key, val in vars(cfg).items():
            try:
                _pickle.dumps(val)
                config_dict[key] = val
            except Exception:
                pass
        if hasattr(self._optimizer, 'lrinv'):
            config_dict.setdefault('lr_inv', self._optimizer.lrinv)
        if hasattr(self._optimizer, 'lrvar'):
            config_dict.setdefault('lr_var', self._optimizer.lrvar)

        frame_lists = [[] for _ in range(n_gpus)]
        for t in range(T):
            frame_lists[t % n_gpus].append(t)

        algo_cls  = type(self)
        A_kwargs  = self._A.get_init_args()
        proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

        self._workers          = []
        self._worker_task_qs   = []
        self._worker_result_qs = []
        self._worker_meta = {
            'inv_numel':   inv_numel,
            'var_numel':   var_numel,
            'frame_lists': frame_lists,
            'n_gpus':      n_gpus,
            'T':           T,
        }

        # Pre-allocated pinned CPU buffer and per-param metadata for async
        # backup/restore — mirrors production _setup_workers in algo.py.
        inv_params_now = self._optimizer.time_invariant_params
        self._inv_param_shapes = [tuple(p.data.shape) for p in inv_params_now]
        self._inv_param_numels = [p.data.numel()       for p in inv_params_now]
        self._inv_backup_pinned = torch.empty(inv_numel, dtype=torch.float32,
                                              pin_memory=True)
        self._inv_restore_stream = torch.cuda.Stream(device=self.device)

        for w, dev_id in enumerate(self._A._devices):
            task_q   = ctx.SimpleQueue()
            result_q = ctx.SimpleQueue()

            init_dict = {
                'project_root':    proj_root,
                'device_id':       dev_id,
                'my_frames':       frame_lists[w],
                'A_init_args':     A_kwargs,
                'y_shm_name':      y_shm.name,
                'y_shape':         y_shape,
                'inv_shm_name':    inv_shm.name,
                'inv_numel':       inv_numel,
                'var_shm_name':    var_shm.name,
                'var_numel':       var_numel,
                'algo_cls_module': algo_cls.__module__,
                'algo_cls_name':   algo_cls.__name__,
                'config_dict':     config_dict,
            }

            proc = ctx.Process(target=_mp_worker_fn_bench,
                               args=(init_dict, task_q, result_q),
                               daemon=True)
            proc.start()
            self._workers.append(proc)
            self._worker_task_qs.append(task_q)
            self._worker_result_qs.append(result_q)
