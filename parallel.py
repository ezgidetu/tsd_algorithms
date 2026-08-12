"""Multi-GPU engine for TSDAlgorithm — frames distributed over GPUs.

Shared/time-invariant params θ get a copy on every GPU; everything attached to
a frame index (per-frame params φ_t, hidden states h_t, projectors,
measurements) lives only on the GPU that owns that frame.

Topology
    N devices → N-1 spawned worker processes.  The main process is rank 0 and
    computes devices[0]'s frame block in-process (_compute_local_block), so it
    is a peer in the collective rather than an idle coordinator.

Communication
    Startup: θ, φ, h and y are published once through shared memory and read
    once by each worker.  Steady state: one 'step' task per iteration over the
    queues, an NCCL all-reduce of the θ-gradient (a sum over frames), and a
    small return of per-frame state to main so it holds the full sequence for
    eval/save.  The all-reduce replaces the old gather-to-main + broadcast star,
    which bottlenecked on GPU 0's single uplink.  DDS / no-θ algorithms skip it
    (their per-frame CG step is local).

Frame assignment
    Frame-wise everywhere → round-robin (best load balance over stochastic
    subsets).  Any map windowed → contiguous blocks, so temporal coupling is
    local except at the two block edges, handled by the halo exchange.

TODO: the multi-GPU protocol has not been exercised end-to-end since the
all-reduce rewrite.  Needs a >1-GPU run before this is trusted in production.
"""

from multiprocessing.shared_memory import SharedMemory
from types import SimpleNamespace
import torch.multiprocessing as _mp
import torch.distributed as dist
import importlib
import inspect
import os
import socket

import numpy as np
import torch

from tomosipo_dynamic.DynamicData import is_dynamic_data


def _free_port():
    """Pick a currently-free TCP port for the NCCL rendezvous.

    Racy in principle (the port is released before NCCL binds it), but this is
    loopback-only and the window is microseconds.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _instantiate_algo(algo_cls, A_worker, y_tensor, config_worker):
    """Instantiate algo_cls, injecting a model module when the signature requires it."""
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


def _read_shm(name, numel):
    """Copy a float32 block out of shared memory and release the handle.

    Main owns and unlinks the segments; workers only read them once at startup.
    """
    shm = SharedMemory(name=name)
    try:
        return np.array(np.ndarray((numel,), dtype=np.float32, buffer=shm.buf))
    finally:
        shm.close()


def _worker_boot(init_dict):
    """Rebuild the solver for one worker rank; returns (algo, dev, no_inv, use_nccl).

    Shared verbatim by _mp_worker_fn and the bench worker (algo_bench.py) so the
    two cannot drift — see CLAUDE.md, "production ↔ bench mirroring".
    """
    import sys
    sys.path.insert(0, init_dict['project_root'])

    from tomosipo_dynamic.DynamicOperator import dynamicoperator

    device_id = init_dict['device_id']
    inv_numel = init_dict['inv_numel']
    var_numel = init_dict['var_numel']
    h_numel   = init_dict['h_numel']
    y_shape   = tuple(init_dict['y_shape'])
    no_inv    = (inv_numel == 0)          # True for DDS / CG-based algorithms

    # --- one-time init data, read out of SHM and detached from it ---
    y_np   = _read_shm(init_dict['y_shm_name'], int(np.prod(y_shape))).reshape(y_shape)
    inv_np = _read_shm(init_dict['inv_shm_name'], inv_numel)
    var_np = _read_shm(init_dict['var_shm_name'], var_numel) if var_numel else None
    h_np   = _read_shm(init_dict['h_shm_name'], h_numel) if h_numel else None

    # --- reconstruct operator and algorithm on this GPU ---
    dev = torch.device(f'cuda:{device_id}')
    torch.cuda.set_device(device_id)   # bind this rank's default device (NCCL uses it)
    A_worker = dynamicoperator(**init_dict['A_init_args'], devices=[device_id])
    y_tensor = torch.from_numpy(y_np).pin_memory()

    config_worker = SimpleNamespace(**init_dict['config_dict'])
    config_worker.device      = dev
    config_worker.gpu_num     = device_id   # needed by TSDAlgorithm.__init__
    config_worker.istest      = False
    config_worker.batch_size  = init_dict['batch_size']   # global B, not local slice
    config_worker.save_period = 10_000_000

    algo_cls = getattr(importlib.import_module(init_dict['algo_cls_module']),
                       init_dict['algo_cls_name'])
    # Reproduce the entry-point seeding (tddip()/mirt()/dds() seed right before
    # constructing the solver) so init-time randomness the param sync does not
    # cover — e.g. TD-DIP's latent trajectory z — is identical on every rank.
    if hasattr(config_worker, 'seed'):
        torch.manual_seed(config_worker.seed)
    algo = _instantiate_algo(algo_cls, A_worker, y_tensor, config_worker)

    # --- one-time sync of θ, φ and h from main; they evolve in step afterwards ---
    algo.set_time_invariant_params_flat(torch.from_numpy(inv_np).to(dev))
    torch.cuda.synchronize(dev)
    if var_np is not None:
        algo.set_time_variant_params_flat(torch.from_numpy(var_np))
        torch.cuda.synchronize(dev)
    if h_np is not None:
        # Thereafter the worker advances its own frames' h_t via hidden_step.
        algo.set_hidden_state_flat(torch.from_numpy(h_np))

    # --- join the NCCL group for the θ-grad all-reduce (has-θ algorithms, N>1) ---
    use_nccl = (not no_inv) and init_dict.get('world_size', 1) > 1
    if use_nccl:
        os.environ['MASTER_ADDR'] = init_dict['master_addr']
        os.environ['MASTER_PORT'] = str(init_dict['master_port'])
        dist.init_process_group('nccl', rank=init_dict['rank'],
                                world_size=init_dict['world_size'])
    return algo, dev, no_inv, use_nccl


def _frame_data(optimizer, frame_results):
    """Per-frame (x_tilde, eps) returned to main on the no-θ (DDS) path.

    Main has no copy of these — the CG step ran on the owning rank — so they
    travel back for it to assemble the full reconstruction.
    """
    out = {}
    for t, fr in frame_results.items():
        eps = fr.get("eps") if isinstance(fr, dict) else None
        if isinstance(eps, torch.Tensor):
            eps = eps.detach().cpu().clone()
        out[t] = (optimizer.time_variant_params[t][0].detach().cpu().clone(), eps)
    return out


def _variant_grads(optimizer, frames):
    """This rank's per-frame variant grads, on CPU, for main's full state.

    φ is tiny next to the ~0.5 GB θ, so this stays a queue transfer.
    """
    if not optimizer.time_variant_grads:
        return {}
    out = {}
    for t in frames:
        g_var = optimizer.time_variant_grads[t]
        out[t] = (g_var[0].detach().cpu()
                  if g_var and len(g_var) > 0 and g_var[0] is not None else None)
    return out


def _mp_worker_fn(init_dict, task_q, result_q):
    """Persistent worker — one per GPU, module-level so it is picklable under 'spawn'.

    Mirrors MultiGPUEngine._compute_local_block below, which runs the same
    per-step protocol for device 0 in the main process (CLAUDE.md, "production
    ↔ bench mirroring").  Keep both in sync.

    Result tuple: (device_id, variant_grads, frame_losses, frame_data)
    """
    algo, dev, no_inv, use_nccl = _worker_boot(init_dict)
    device_id = init_dict['device_id']

    while True:
        task = task_q.get()
        if task is None:            # shutdown
            break
        if not (isinstance(task, tuple) and task[0] == 'step'):
            continue

        # batch_frames = this rank's share of the sampled batch (may repeat a
        # frame under with-replacement sampling; may be empty — the rank then
        # contributes a zero θ-grad but still joins the all-reduce).
        halo, batch_frames = task[1], task[2]
        algo._optimizer.zero_grad()

        if algo.data_consistency_map_temporal_scope == 'windowed':
            # Inject the boundary neighbor params main sent, then run the
            # chunked windowed batch over this rank's share — its halo
            # regenerates x_{t±1} locally from the injected (replicated θ).
            for t_nb, phi_nb in halo.items():
                algo._optimizer.time_variant_params[t_nb][0].copy_(phi_nb.to(dev))
            frame_results = algo._windowed_batch(batch_frames, algo.current_state())
        else:
            frame_results = {t: algo.update_frame(t) for t in batch_frames}
        frame_losses = {t: algo._frame_result_loss(frame_results[t])
                        for t in frame_results}
        torch.cuda.synchronize(dev)

        frame_data = {}
        variant_grads = {}
        if no_inv:
            # DDS: the per-frame CG step is local (no shared θ to reduce);
            # step, advance this worker's h_t, and ship x_tilde back to main.
            algo._optimizer.step()
            frame_data = _frame_data(algo._optimizer, frame_results)
            algo.hidden_step(algo.current_state(), frame_results)
        else:
            variant_grads = _variant_grads(algo._optimizer, frame_results)
            gflat = algo.get_time_invariant_grad_flat()
            if use_nccl:
                dist.all_reduce(gflat, op=dist.ReduceOp.SUM)
            algo.set_time_invariant_grad_flat(gflat)
            # R_theta is data-independent and theta is identical on every rank
            # here, so each rank adds it locally to the all-reduced gradient.
            # Applying it on main only (or before the reduce) would leave main's
            # theta and the workers' drifting apart step by step.
            algo._apply_invariant_regularizer()
            algo._optimizer.step()        # θ (all-reduced) + this block's φ
            torch.cuda.synchronize(dev)

        result_q.put((device_id, variant_grads, frame_losses, frame_data))


# ---------------------------------------------------------------------------
# MultiGPUEngine — worker management + per-step gradient exchange
# ---------------------------------------------------------------------------

class MultiGPUEngine:
    """Frame-parallel execution over GPUs for TSDAlgorithm.

    Used when every map is 'frame-wise' or 'windowed' (never 'global'); the
    dispatch decision itself lives in TSDAlgorithm.update_batch.  Workers
    spawn lazily on the first multi-GPU batch.
    """

    # Spawn target — bench subclasses point this at their instrumented worker.
    _worker_fn = staticmethod(_mp_worker_fn)

    # Lazily populated; class-level default so single-GPU runs never touch this.
    _workers = None

    # ---------- setup / teardown ----------

    def _assign_frames(self, T, n_gpus):
        """Frame → GPU assignment: contiguous blocks when any map couples
        neighbouring frames (edges handled by _halo_for_worker), else
        round-robin."""
        coupled = any(scope != 'frame-wise' for scope in
                      (self.prior_map_temporal_scope,
                       self.data_consistency_map_temporal_scope,
                       self.hidden_step_temporal_scope))
        if coupled:
            block = -(-T // n_gpus)  # ceil
            return [list(range(w * block, min((w + 1) * block, T)))
                    for w in range(n_gpus)]
        return [list(range(w, T, n_gpus)) for w in range(n_gpus)]

    def _publish_shm(self, values, numel):
        """Allocate a one-time-init SHM block and fill it; returns its name."""
        shm = SharedMemory(create=True, size=max(int(numel) * 4, 1))
        self._shm_blocks.append(shm)
        if values is not None and numel:
            np.ndarray((numel,), dtype=np.float32, buffer=shm.buf)[:] = values
        return shm.name

    def _y_as_numpy(self):
        """Measurements as a contiguous float32 array for the workers' SHM block.

        Workers read y from SHM (full stack, one-time init), so a streaming y
        must be materialized here; the single-GPU path keeps it lazy.
        """
        if is_dynamic_data(self._y):
            y = torch.as_tensor(self._y.materialize(device="cpu"))
        else:
            y = self._y if isinstance(self._y, torch.Tensor) else torch.as_tensor(self._y)
        return np.array(y.cpu() if y.is_cuda else y, dtype=np.float32)

    def _setup_workers(self):
        """Spawn one worker per GPU except device 0, which the main process runs."""
        ctx      = _mp.get_context('spawn')
        devices  = self._A.devices
        n_gpus   = len(devices)
        T        = self._A.num_bins

        def _flat(getter):
            flat = getter()
            if flat is None:
                return None, 0
            return flat.detach().cpu().numpy().ravel(), flat.numel()

        inv_np, inv_numel = _flat(self.get_time_invariant_params_flat)
        var_np, var_numel = _flat(self.get_time_variant_params_flat)
        h_np,   h_numel   = _flat(self.get_hidden_state_flat)
        y_np              = self._y_as_numpy()
        y_shape           = tuple(y_np.shape)

        self._shm_blocks = []
        inv_name = self._publish_shm(inv_np, inv_numel)
        var_name = self._publish_shm(var_np, max(var_numel, 1))
        h_name   = self._publish_shm(h_np,   max(h_numel, 1))
        y_name   = self._publish_shm(y_np.ravel(), y_np.size)

        A_kwargs    = self._A.get_init_args()
        config_dict = self._build_config_dict()
        proj_root   = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

        # The main process doubles as the worker for devices[0]: it computes that
        # GPU's frame block in-process (no separate worker there), so device 0
        # holds one solver instead of main + worker.  A single-device operator
        # drives main's local FP/BP (self._A stays multi-device for dispatch).
        from tomosipo_dynamic.DynamicOperator import dynamicoperator
        frame_lists   = self._assign_frames(T, n_gpus)
        self._A_local = dynamicoperator(**A_kwargs, devices=[devices[0]])
        self._has_inv = inv_numel > 0

        # NCCL rendezvous for the θ-grad all-reduce (has-θ algorithms, N>1).
        # Main is rank 0 (it owns device-0's block), workers w are ranks 1..N-1.
        self._use_nccl = self._has_inv and n_gpus > 1
        master_addr    = '127.0.0.1'
        master_port    = _free_port()

        self._workers          = []
        self._worker_task_qs   = []
        self._worker_result_qs = []
        self._worker_meta = {
            'frame_lists':   frame_lists,
            'worker_frames': frame_lists[1:],   # aligned with the worker lists below
        }

        # Workers cover devices[1:]; devices[0]'s block is run by the main process.
        for w in range(1, n_gpus):
            init_dict = {
                'project_root':    proj_root,
                'device_id':       devices[w],
                'batch_size':      self.B,          # global B for grad normalization
                'A_init_args':     A_kwargs,
                'y_shm_name':      y_name,
                'y_shape':         y_shape,
                'inv_shm_name':    inv_name,
                'inv_numel':       inv_numel,
                'var_shm_name':    var_name,
                'var_numel':       var_numel,
                'h_shm_name':      h_name,
                'h_numel':         h_numel,
                'algo_cls_module': type(self).__module__,
                'algo_cls_name':   type(self).__name__,
                'config_dict':     config_dict,
                'rank':            w,
                'world_size':      n_gpus,
                'master_addr':     master_addr,
                'master_port':     master_port,
            }
            task_q, result_q = ctx.SimpleQueue(), ctx.SimpleQueue()
            proc = ctx.Process(target=self._worker_fn,
                               args=(init_dict, task_q, result_q),
                               daemon=True)
            proc.start()
            self._workers.append(proc)
            self._worker_task_qs.append(task_q)
            self._worker_result_qs.append(result_q)

        # Main joins the group as rank 0 (blocks until all workers rendezvous).
        if self._use_nccl:
            os.environ['MASTER_ADDR'] = master_addr
            os.environ['MASTER_PORT'] = str(master_port)
            torch.cuda.set_device(devices[0])
            dist.init_process_group('nccl', rank=0, world_size=n_gpus)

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
        """Best-effort shutdown; runs from __del__, so nothing here may raise."""
        if self._workers is None:
            return
        for tq in self._worker_task_qs:
            try: tq.put(None)
            except Exception: pass
        for proc in self._workers:
            proc.join(timeout=10)
            if proc.is_alive():
                proc.terminate()
        if getattr(self, '_use_nccl', False) and dist.is_initialized():
            try: dist.destroy_process_group()
            except Exception: pass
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

    # ---------- per-step protocol ----------

    def _halo_for_worker(self, frames):
        """Boundary-neighbor variant params for a contiguous block, read from
        main's current (post-last-step) state — the Jacobi neighbors at step
        start.  Workers regenerate x_{t±R} from these + replicated θ, where R
        is self.temporal_radius (widened at init to the widest required_radius
        among attached coupling regularizers, e.g. 2 for a curvature R_Phi term).
        """
        # No per-frame variant params (e.g. TDDIP: neighbours are regenerable
        # from deterministic z + the all-reduced θ) → nothing to exchange.
        if not frames or not self._optimizer.time_variant_params:
            return {}
        R = self.temporal_radius
        neighbors = (list(range(frames[0] - R, frames[0]))
                     + list(range(frames[-1] + 1, frames[-1] + 1 + R)))
        return {t: self._optimizer.time_variant_params[t][0].detach().cpu()
                for t in neighbors if 0 <= t < self.T}

    def _compute_local_block(self, frames, t_list, windowed):
        """Run device-0's frame block in the main process (it is worker 0).

        Mirrors _mp_worker_fn's compute above (CLAUDE.md, "production ↔ bench
        mirroring" — keep both in sync), on a single-device operator so all
        FP/BP stay on device 0.  Main already holds every variant param, so it
        builds its own neighbours — no halo injection needed.
        Returns (g_inv_flat | None, losses, frame_results, frame_data).
        """
        block = set(frames)
        frames = [t for t in t_list if t in block]   # this rank's share of the batch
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
                # No-inv (DDS): the per-frame step happens here, like the worker.
                self._optimizer.step()
                frame_data = _frame_data(self._optimizer, {t: fr.get(t) for t in frames})
                self.hidden_step(state, fr)
        finally:
            self._A = A_saved
        return g_inv, losses, fr, frame_data

    def _fold_worker_results(self, t_list, all_vgrads, all_losses, all_frame_data):
        """Fold the workers' returns into main's state so it holds the full
        per-frame sequence for eval/save/output."""
        # Worker frames' variant grads (main's own block grads are already set).
        if self._optimizer.time_variant_grads and not all_frame_data:
            for t, g_cpu in all_vgrads.items():
                if g_cpu is not None:
                    self._optimizer.time_variant_grads[t] = [g_cpu.to(self.device)]

        self._last_frame_results = {t: {"loss": all_losses[t]} for t in t_list}
        for t, (x_tilde_cpu, eps_cpu) in all_frame_data.items():
            param = self._optimizer.time_variant_params[t][0]
            param.copy_(x_tilde_cpu.to(param.device, non_blocking=True))
            if t in self._last_frame_results:
                self._last_frame_results[t]["eps"] = (
                    eps_cpu.to(self.device, non_blocking=True)
                    if isinstance(eps_cpu, torch.Tensor) else eps_cpu
                )

    def _multi_gpu_batch(self, t_list):
        """One-step SPMD batch.

        Every rank computes its frame block; the θ-grad is all-reduced across
        ranks (main = rank 0); each rank steps.  Variant grads gather to main
        (tiny) so it keeps the full per-frame state for eval/save/output.
        """
        frame_lists   = self._worker_meta['frame_lists']
        worker_frames = self._worker_meta['worker_frames']
        windowed      = self.data_consistency_map_temporal_scope == 'windowed'

        # Every rank must join the same all_reduce collective each step, so all
        # workers get a task; each computes only its share of the sampled batch
        # (empty share → zero θ-grad contribution).
        for i, blk in enumerate(worker_frames):
            share = [t for t in t_list if t in set(blk)]
            halo  = self._halo_for_worker(share) if windowed else {}
            self._worker_task_qs[i].put(('step', halo, share))

        main_g_inv, all_losses, _main_fr, all_frame_data = \
            self._compute_local_block(frame_lists[0], t_list, windowed)

        # ---- all-reduce θ-grad across all ranks (rank 0 = main) ----
        if self._has_inv:
            if self._use_nccl:
                dist.all_reduce(main_g_inv, op=dist.ReduceOp.SUM)
            self.set_time_invariant_grad_flat(main_g_inv)

        # ---- collect workers' variant grads / losses / DDS frame_data ----
        all_vgrads = {}
        for result_q in self._worker_result_qs:
            _, variant_grads, frame_losses, frame_data = result_q.get()
            all_losses.update(frame_losses)
            all_vgrads.update(variant_grads)
            all_frame_data.update(frame_data)

        self._fold_worker_results(t_list, all_vgrads, all_losses, all_frame_data)

        # ---- main steps (θ all-reduced + all φ); no-inv already stepped ----
        if self._has_inv:
            self._apply_invariant_regularizer()
            self._opt_vars = self._optimizer.step()

        return float(np.mean([all_losses[t] for t in t_list]))
