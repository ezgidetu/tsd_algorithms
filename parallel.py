"""Multi-GPU engine for TSDAlgorithm — frames distributed over GPUs.

This module is the software side of the "Multi-GPU Logic" section in
CLAUDE.tex.  algo.py stays close to the math (the three maps Ψ, Γ, H);
everything about worker processes, shared memory and gradient exchange
lives here.

Per Table 2 (state placement): shared/time-invariant params θ get a copy
on every GPU; everything attached to a frame index (per-frame params φ_t,
hidden states h_t, projectors, measurements) lives only on the GPU that
owns that frame.  The only per-iteration communication is the reduce of
the shared-parameter gradient — a sum over frames (Table 1, Q2).
"""

from multiprocessing.shared_memory import SharedMemory
import torch.multiprocessing as _mp
import importlib
import os

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Worker process function (module-level so it is picklable under 'spawn')
# ---------------------------------------------------------------------------
# Each worker owns a contiguous slice of frames (round-robin assignment).
# It keeps its own GPU-resident copies of ALL time-invariant params
# and the variant params for its assigned frames.
#
# time-invariant params and the variant params are synced from SHM once at startup.
# After that they evolve in sync with the main process via gradient updates.
#
# CUDA IPC gradient exchange (no SHM for gradients):
#
#   Phase 1  ('compute')
#     - zero_grad; run update_frame for each assigned frame
#     - put (device_id, g_inv_gpu, variant_grads, frame_losses) in result_q
#       (PyTorch ForkingPickler handles CUDA IPC without D2H and SHM write)
#       Here main receives #device many tensors, launches concurrent H2D to GPU 0
#       using separate CUDA streams. All PCIe links run in parallel.
#
#   Phase 2  ('apply', total_grad_tensor)
#     - receive from task_q (IPC-mapped GPU tensor from main's device)
#     - .to(dev) — GPU-to-GPU via PCIe P2P or system-memory staging
#     - set as time_invariant_grads[0]; call optimizer.step()
#       Here main puts total_grad in task_qs, workers receive and
#       do concurrent .to(dev) on their own PCIe links
#
# Because all workers start from the same initial time-invariant params and apply identical
# total_grad each step, their local time-invariant params copies remain identical to
# the main process's time-invariant params at all times.  No per-step broadcast is needed.
# ---------------------------------------------------------------------------

def _instantiate_algo(algo_cls, A_worker, y_tensor, config_worker):
    """Instantiate algo_cls, injecting a model module when the signature requires it."""
    import inspect
    if 'model' in inspect.signature(algo_cls.__init__).parameters:
        model_name = getattr(config_worker, 'model', None)
        if model_name is None:
            raise RuntimeError(
                f"{algo_cls.__name__}.__init__ requires 'model' but "
                "'config.model' is not set in config_dict"
            )
        model_mod = importlib.import_module(
            f"tsd_algorithms.models.{model_name.lower()}"
        )
        return algo_cls(A_worker, y_tensor, model_mod, config_worker)
    return algo_cls(A_worker, y_tensor, config_worker)


def _mp_worker_fn(init_dict, task_q, result_q):
    """
    Persistent worker — one per GPU.

    SHM layout (one-time init only)
    ----------
    inv_shm        (inv_numel,)       main → workers  ONE-TIME init
    var_shm        (var_numel,)       main → workers  ONE-TIME init
    y_shm          (T, *proj_shape)   constant        one-time init

    Gradient exchange uses CUDA IPC via torch.multiprocessing queues.
    Result tuple: (device_id, grad_x_send_buf, variant_grads, frame_losses, frame_data)
    """
    import sys
    sys.path.insert(0, init_dict['project_root'])

    import torch
    import numpy as np
    from multiprocessing.shared_memory import SharedMemory
    from types import SimpleNamespace
    from tomosipo_dynamic.DynamicOperator import dynamicoperator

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
            algo._optimizer.zero_grad()
            frame_results_local = {}
            frame_losses = {}
            if algo.data_consistency_map_temporal_scope == 'windowed':
                # Inject the boundary neighbor params main sent, then run the
                # chunked windowed batch over this worker's block — its halo
                # regenerates x_{t±1} locally from the injected (replicated θ).
                for t_nb, phi_nb in halo.items():
                    algo._optimizer.time_variant_params[t_nb][0].copy_(phi_nb.to(dev))
                state = algo.current_state()
                frame_results_local = algo._windowed_batch(my_frames, state)
                frame_losses = {t: algo._frame_result_loss(frame_results_local[t])
                                for t in my_frames}
            else:
                for t in my_frames:
                    frame_result = algo.update_frame(t)
                    frame_results_local[t] = frame_result
                    frame_losses[t] = algo._frame_result_loss(frame_result)

            # Synchronize before reading gradients.
            torch.cuda.synchronize(dev)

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

            # For no-inv algorithms (DDS): run the per-frame optimizer step
            # (CG) locally, then advance this worker's own h_t via hidden_step
            # so the next step's prior_map reads the correct noisy state.
            # Deterministic noise keeps each worker's h_t identical to main's.
            # x_tilde (= phi_t this step) is still sent so main runs the same
            # hidden_step over all frames and ends with the full reconstruction.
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

            result_q.put((device_id, inv_grad_to_send, variant_grads, frame_losses, frame_data))

        # ---- Phase 2: apply total gradient update ----------------------
        elif isinstance(task, tuple) and task[0] == 'apply':
            _, total_grad_ipc = task

            if total_grad_ipc is not None:
                total_grad_local = total_grad_ipc.to(dev)
                torch.cuda.synchronize(dev)

                algo.set_time_invariant_grad_flat(total_grad_local)
                algo._optimizer.step()
                torch.cuda.synchronize(dev)

                algo._optimizer.time_invariant_grads[0] = None
                del total_grad_local, total_grad_ipc
            # else: no-inv algorithm (DDS) — step already ran in Phase 1; no-op.

            result_q.put(device_id)


# ---------------------------------------------------------------------------
# MultiGPUMixin — worker management + two-phase gradient exchange
# ---------------------------------------------------------------------------

class MultiGPUMixin:
    """Frame-parallel execution over GPUs for TSDAlgorithm.

    Only used when every map has 'frame-wise' temporal scope (Table 1);
    the dispatch decision itself lives in TSDAlgorithm.update_batch.
    Workers spawn lazily on the first multi-GPU batch.
    """

    # Spawn target — bench subclasses point this at their instrumented worker.
    _worker_fn = staticmethod(_mp_worker_fn)

    # Lazily populated; class-level defaults so single-GPU runs never touch this.
    _workers = None

    def _assign_frames(self, T, n_gpus):
        """Frame → GPU assignment.

        Frame-wise everywhere: round-robin (best load balance over stochastic
        subsets).  Any map windowed/global: contiguous blocks, so temporal
        coupling is local except at the two block edges (Table 3 neighbor case).
        """
        coupled = (self.prior_map_temporal_scope != 'frame-wise'
                   or self.data_consistency_map_temporal_scope != 'frame-wise'
                   or self.hidden_step_temporal_scope != 'frame-wise')
        lists = [[] for _ in range(n_gpus)]
        if coupled:
            block = -(-T // n_gpus)  # ceil
            for w in range(n_gpus):
                lists[w] = list(range(w * block, min((w + 1) * block, T)))
        else:
            for t in range(T):
                lists[t % n_gpus].append(t)
        return lists

    def _setup_workers(self):
        """Spawn one worker per GPU except device 0, which the main process runs."""
        ctx = _mp.get_context('spawn')

        n_gpus    = len(self._A._devices)
        T         = self._A.num_bins

        inv_flat  = self.get_time_invariant_params_flat()
        inv_numel = inv_flat.numel()

        var_flat  = self.get_time_variant_params_flat()
        var_numel = var_flat.numel() if var_flat is not None else 0

        h_flat  = self.get_hidden_state_flat()
        h_numel = h_flat.numel() if h_flat is not None else 0

        y_cpu = self._y if isinstance(self._y, torch.Tensor) else torch.as_tensor(self._y)
        if y_cpu.is_cuda:
            y_cpu = y_cpu.cpu()
        y_np    = np.array(y_cpu, dtype=np.float32)
        y_shape = tuple(y_np.shape)
        y_numel = int(y_np.size)

        self._shm_blocks = []

        def _alloc(numel):
            shm = SharedMemory(create=True, size=max(int(numel * 4), 1))
            self._shm_blocks.append(shm)
            return shm

        inv_shm = _alloc(inv_numel)
        var_shm = _alloc(max(var_numel, 1))
        h_shm   = _alloc(max(h_numel, 1))
        y_shm   = _alloc(y_numel)

        inv_arr = np.ndarray((inv_numel,),         dtype=np.float32, buffer=inv_shm.buf)
        var_arr = np.ndarray((max(var_numel, 1),), dtype=np.float32, buffer=var_shm.buf)
        h_arr   = np.ndarray((max(h_numel, 1),),   dtype=np.float32, buffer=h_shm.buf)
        y_arr   = np.ndarray(y_shape,              dtype=np.float32, buffer=y_shm.buf)

        inv_arr[:] = inv_flat.detach().cpu().numpy()
        if var_flat is not None:
            var_arr[:var_numel] = var_flat.numpy()
        if h_flat is not None:
            h_arr[:h_numel] = h_flat.numpy()
        y_arr[:] = y_np

        config_dict = self._build_config_dict()

        frame_lists = self._assign_frames(T, n_gpus)
        devices     = list(self._A._devices)

        algo_cls  = type(self)
        A_kwargs  = self._A.get_init_args()
        proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

        # The main process doubles as the worker for devices[0]: it computes that
        # GPU's frame block in-process (no separate worker there), so device 0
        # holds one solver instead of main + worker.  A single-device operator
        # drives main's local FP/BP (self._A stays multi-device for dispatch).
        from tomosipo_dynamic.DynamicOperator import dynamicoperator
        self._A_local     = dynamicoperator(**A_kwargs, devices=[devices[0]])
        self._main_frames = frame_lists[0]
        self._has_inv     = inv_numel > 0

        self._workers          = []
        self._worker_task_qs   = []
        self._worker_result_qs = []
        self._worker_meta = {
            'inv_numel':     inv_numel,
            'var_numel':     var_numel,
            'frame_lists':   frame_lists,
            'worker_frames': frame_lists[1:],   # aligned with the worker lists below
            'n_gpus':        n_gpus,
            'T':             T,
        }

        # Workers cover devices[1:]; device[0]'s block is run by the main process.
        for w in range(1, n_gpus):
            dev_id   = devices[w]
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
                'h_shm_name':      h_shm.name,
                'h_numel':         h_numel,
                'algo_cls_module': algo_cls.__module__,
                'algo_cls_name':   algo_cls.__name__,
                'config_dict':     config_dict,
            }

            proc = ctx.Process(target=self._worker_fn,
                               args=(init_dict, task_q, result_q),
                               daemon=True)
            proc.start()
            self._workers.append(proc)
            self._worker_task_qs.append(task_q)
            self._worker_result_qs.append(result_q)

    def _build_config_dict(self):
        """Serialise self._config into a picklable dict for worker processes."""
        import pickle as _pickle
        config_dict = {}
        for key, val in vars(self._config).items():
            try:
                _pickle.dumps(val)
                config_dict[key] = val
            except Exception:
                pass
        if hasattr(self._optimizer, 'lrinv'):
            config_dict.setdefault('lr_inv', self._optimizer.lrinv)
        if hasattr(self._optimizer, 'lrvar'):
            config_dict.setdefault('lr_var', self._optimizer.lrvar)
        return config_dict

    def _teardown_workers(self):
        if self._workers is None:
            return
        for tq in self._worker_task_qs:
            try: tq.put(None)
            except Exception: pass
        for proc in self._workers:
            proc.join(timeout=10)
            if proc.is_alive():
                proc.terminate()
        for shm in getattr(self, '_shm_blocks', []):
            try: shm.close(); shm.unlink()
            except Exception: pass
        self._workers    = None
        self._shm_blocks = []

    def __del__(self):
        try:
            self._teardown_workers()
        except Exception:
            pass

    def _halo_for_worker(self, frames):
        """Boundary-neighbor variant params for a contiguous block, read from
        main's current (post-last-step) state — the Jacobi neighbors at step
        start.  Workers regenerate x_{t±1} from these + replicated θ.
        """
        if not frames:
            return {}
        halo = {}
        for t_nb in (frames[0] - 1, frames[-1] + 1):
            if 0 <= t_nb < self.T:
                halo[t_nb] = self._optimizer.time_variant_params[t_nb][0].detach().cpu()
        return halo

    def _compute_local_block(self, frames, t_list, windowed):
        """Run device-0's frame block in the main process (it is worker 0).

        Mirrors the worker Phase-1 compute, on a single-device operator so all
        FP/BP stay on device 0.  Main already holds every variant param, so it
        builds its own neighbours — no halo injection needed.  Returns
        (g_inv_flat | None, losses, frame_results, frame_data).
        """
        frames = [t for t in frames if t in t_list]
        A_saved = self._A
        self._A = self._A_local
        try:
            self._optimizer.zero_grad()
            state = self.current_state()
            if windowed:
                fr = self._windowed_batch(frames, state)
            else:
                fr = {t: self.update_frame(t) for t in frames}
            torch.cuda.synchronize(self.device)

            g_inv  = self.get_time_invariant_grad_flat() if self._has_inv else None
            losses = {t: self._frame_result_loss(fr[t]) for t in frames}

            frame_data = {}
            if not self._has_inv:
                # No-inv (DDS): per-frame step happens here, like the worker.
                self._optimizer.step()
                for t in frames:
                    x_tilde = self._optimizer.time_variant_params[t][0].detach().cpu().clone()
                    eps = None
                    fr_t = fr.get(t)
                    if isinstance(fr_t, dict):
                        eps_t = fr_t.get("eps")
                        if eps_t is not None:
                            eps = (eps_t.detach().cpu().clone()
                                   if isinstance(eps_t, torch.Tensor) else eps_t)
                    frame_data[t] = (x_tilde, eps)
                self.hidden_step(state, fr)
        finally:
            self._A = A_saved
        return g_inv, losses, fr, frame_data

    def _multi_gpu_batch(self, t_list):
        """Two-phase exchange; the main process doubles as the device-0 worker."""
        meta          = self._worker_meta
        frame_lists   = meta['frame_lists']
        worker_frames = meta['worker_frames']
        windowed = self.data_consistency_map_temporal_scope == 'windowed'

        # Worker lists are aligned with frame_lists[1:].
        active = [i for i, frames in enumerate(worker_frames)
                  if any(t in t_list for t in frames)]

        # ---- Phase 1: kick off workers, then compute device-0's block here ----
        for i in active:
            halo = self._halo_for_worker(worker_frames[i]) if windowed else {}
            self._worker_task_qs[i].put(('compute', halo))

        main_g_inv, all_losses, _main_fr, all_frame_data = \
            self._compute_local_block(frame_lists[0], t_list, windowed)

        worker_results = [self._worker_result_qs[i].get() for i in active]

        # ---- Reduce θ-grad: device-0 (local) + every worker ----
        all_vgrads = {}
        total_grad = main_g_inv
        for (_, g_inv_gpu, variant_grads, frame_losses, frame_data) in worker_results:
            all_losses.update(frame_losses)
            all_vgrads.update(variant_grads)
            all_frame_data.update(frame_data)
            if g_inv_gpu is not None:
                g = g_inv_gpu.to(self.device, copy=True)
                total_grad = g if total_grad is None else total_grad.add_(g)
        del worker_results

        if total_grad is not None:
            self.set_time_invariant_grad_flat(total_grad)
        # Worker frames' variant grads (main's own are already in the optimizer).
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

        # ---- Phase 2: broadcast total θ-grad; workers apply + step ----
        for i in active:
            self._worker_task_qs[i].put(('apply', total_grad))
        for i in active:
            self._worker_result_qs[i].get()

        # Main's invariant-param update (skipped for no-inv: its block already
        # stepped in _compute_local_block, like the workers did in Phase 1).
        if self._has_inv:
            self._apply_invariant_prior()
            self._opt_vars = self._optimizer.step()

        return float(np.mean([all_losses[t] for t in t_list]))
