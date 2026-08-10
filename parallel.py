"""Multi-GPU engine for TSDAlgorithm — frames distributed over GPUs.

Everything about worker processes, shared memory and gradient exchange
lives here. Shared/time-invariant params θ get a copy
on every GPU; everything attached to a frame index (per-frame params φ_t,
hidden states h_t, projectors, measurements) lives only on the GPU that
owns that frame.  The only per-iteration communication is the reduce of
the shared-parameter gradient, a sum over frames.

TODO: fully vibe-coded. Need to be checked.
"""

from multiprocessing.shared_memory import SharedMemory
import torch.multiprocessing as _mp
import torch.distributed as dist
import importlib
import os
import socket

import numpy as np
import torch

from tomosipo_dynamic.DynamicData import is_dynamic_data


def _free_port():
    """Pick a currently-free TCP port for the NCCL rendezvous."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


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
# Gradient exchange: NCCL all-reduce (replaces the old gather-to-main + broadcast
# star, which bottlenecked on GPU 0's single uplink — O(N) traffic there).
#
#   One 'step' task per iteration:
#     - zero_grad; run update_frame for each assigned frame (accumulates the
#       shared-parameter gradient θ-grad summed over this rank's frames, plus
#       per-frame variant grads).
#     - θ-grad: every rank calls dist.all_reduce(SUM) → all ranks hold the total
#       θ-grad (sum over all frames); each then steps its optimizer. Bandwidth-
#       optimal, uses all links in parallel.
#     - variant grads + losses are still sent to main so it keeps the full
#       per-frame state current for eval/save/output (φ is tiny vs the 0.5 GB θ).
#
# Main is rank 0 (it also owns device-0's frame block, see _compute_local_block),
# so it participates in the same all-reduce and stays in sync — no separate
# broadcast. DDS / no-θ algorithms skip the all-reduce (per-frame CG step is local).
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

    Mirrors MultiGPUEngine._compute_local_block below, which runs the same
    per-step protocol for device 0 in the main process (CLAUDE.md, "production
    ↔ bench mirroring"). Keep both in sync.

    SHM layout (one-time init only)
    ----------
    inv_shm        (inv_numel,)       main → workers  ONE-TIME init
    var_shm        (var_numel,)       main → workers  ONE-TIME init
    y_shm          (T, *proj_shape)   constant        one-time init

    θ-grad is all-reduced over NCCL; only small state returns to main.
    Result tuple: (device_id, variant_grads, frame_losses, frame_data)
    """
    import sys
    sys.path.insert(0, init_dict['project_root'])

    import torch
    import numpy as np
    from multiprocessing.shared_memory import SharedMemory
    from types import SimpleNamespace
    from tomosipo_dynamic.DynamicOperator import dynamicoperator

    device_id   = init_dict['device_id']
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
    torch.cuda.set_device(device_id)   # bind this rank's default device (NCCL uses it)
    A_worker = dynamicoperator(**A_kwargs, devices=[device_id])

    y_np = np.array(y_arr, dtype=np.float32)
    y_tensor = torch.from_numpy(y_np).pin_memory()

    config_worker = SimpleNamespace(**init_dict['config_dict'])
    config_worker.device      = dev
    config_worker.gpu_num     = device_id   # needed by TSDAlgorithm.__init__
    config_worker.istest      = False
    config_worker.batch_size  = init_dict['batch_size']   # global B, not local slice
    config_worker.save_period = 10_000_000

    mod      = importlib.import_module(init_dict['algo_cls_module'])
    algo_cls = getattr(mod, init_dict['algo_cls_name'])
    # Reproduce the entry-point seeding (tddip()/mirt()/dds() seed right before
    # constructing the solver) so init-time randomness the param sync does not
    # cover — e.g. TD-DIP's latent trajectory z — is identical on every rank.
    if hasattr(config_worker, 'seed'):
        torch.manual_seed(config_worker.seed)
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

    # Join the NCCL process group for θ-grad all-reduce (has-θ algorithms, N>1).
    use_nccl = (not no_inv) and init_dict.get('world_size', 1) > 1
    if use_nccl:
        os.environ['MASTER_ADDR'] = init_dict['master_addr']
        os.environ['MASTER_PORT'] = str(init_dict['master_port'])
        dist.init_process_group('nccl', rank=init_dict['rank'],
                                world_size=init_dict['world_size'])

    # ------------------------------------------------------------------
    # Main loop — one 'step' task per iteration
    # ------------------------------------------------------------------
    while True:
        task = task_q.get()
        if task is None:            # shutdown
            break

        if isinstance(task, tuple) and task[0] == 'step':
            # batch_frames = this rank's share of the sampled batch (may repeat
            # a frame under with-replacement sampling; may be empty — the rank
            # then contributes a zero θ-grad but still joins the all-reduce).
            halo, batch_frames = task[1], task[2]
            algo._optimizer.zero_grad()
            frame_results_local = {}
            frame_losses = {}
            if algo.data_consistency_map_temporal_scope == 'windowed':
                # Inject the boundary neighbor params main sent, then run the
                # chunked windowed batch over this rank's share — its halo
                # regenerates x_{t±1} locally from the injected (replicated θ).
                for t_nb, phi_nb in halo.items():
                    algo._optimizer.time_variant_params[t_nb][0].copy_(phi_nb.to(dev))
                state = algo.current_state()
                frame_results_local = algo._windowed_batch(batch_frames, state)
                frame_losses = {t: algo._frame_result_loss(frame_results_local[t])
                                for t in batch_frames}
            else:
                for t in batch_frames:
                    frame_result = algo.update_frame(t)
                    frame_results_local[t] = frame_result
                    frame_losses[t] = algo._frame_result_loss(frame_result)
            torch.cuda.synchronize(dev)

            frame_data = {}
            variant_grads = {}
            if no_inv:
                # DDS: per-frame CG step is local (no shared θ to reduce); advance
                # this worker's h_t and send x_tilde so main assembles the full recon.
                algo._optimizer.step()
                for t in frame_results_local:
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
            else:
                # Read the computed frames' variant grads (to send to main for
                # its full state), then all-reduce the θ-grad and step.
                if algo._optimizer.time_variant_grads:
                    for t in frame_results_local:
                        g_var = algo._optimizer.time_variant_grads[t]
                        variant_grads[t] = (g_var[0].detach().cpu()
                                            if g_var and len(g_var) > 0 and g_var[0] is not None
                                            else None)
                gflat = algo.get_time_invariant_grad_flat()
                if use_nccl:
                    dist.all_reduce(gflat, op=dist.ReduceOp.SUM)
                algo.set_time_invariant_grad_flat(gflat)
                algo._optimizer.step()        # θ (all-reduced) + this block's φ
                torch.cuda.synchronize(dev)

            result_q.put((device_id, variant_grads, frame_losses, frame_data))


# ---------------------------------------------------------------------------
# MultiGPUEngine — worker management + two-phase gradient exchange
# ---------------------------------------------------------------------------

class MultiGPUEngine:
    """Frame-parallel execution over GPUs for TSDAlgorithm.

    Used when every map is 'frame-wise' or 'windowed' (never 'global'); the
    dispatch decision itself lives in TSDAlgorithm.update_batch.  Workers
    spawn lazily on the first multi-GPU batch.
    """

    # Spawn target — bench subclasses point this at their instrumented worker.
    _worker_fn = staticmethod(_mp_worker_fn)

    # Lazily populated; class-level defaults so single-GPU runs never touch this.
    _workers = None

    def _assign_frames(self, T, n_gpus):
        """Frame → GPU assignment.

        Frame-wise everywhere: round-robin (best load balance over stochastic
        subsets).  Any map windowed/global: contiguous blocks, so temporal
        coupling is local except at the two block edges, handled by the
        boundary halo exchange (_halo_for_worker).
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

        n_gpus    = len(self._A.devices)
        T         = self._A.num_bins

        inv_flat  = self.get_time_invariant_params_flat()
        inv_numel = inv_flat.numel()

        var_flat  = self.get_time_variant_params_flat()
        var_numel = var_flat.numel() if var_flat is not None else 0

        h_flat  = self.get_hidden_state_flat()
        h_numel = h_flat.numel() if h_flat is not None else 0

        if is_dynamic_data(self._y):
            # Workers read y from SHM (full stack, one-time init), so a
            # streaming y must be materialized here; the single-GPU path
            # keeps it lazy.
            y_cpu = torch.as_tensor(self._y.materialize(device="cpu"))
        else:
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
        devices     = self._A.devices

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

        # NCCL rendezvous for θ-grad all-reduce (has-θ algorithms, N>1). Main is
        # rank 0 (it owns device-0's block), workers w are ranks 1..N-1.
        self._use_nccl = self._has_inv and n_gpus > 1
        master_addr    = '127.0.0.1'
        master_port    = _free_port()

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
                'batch_size':      self.B,          # global B for grad normalization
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
                'rank':            w,
                'world_size':      n_gpus,
                'master_addr':     master_addr,
                'master_port':     master_port,
            }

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
        neighbors = list(range(frames[0] - R, frames[0])) + list(range(frames[-1] + 1, frames[-1] + 1 + R))
        halo = {}
        for t_nb in neighbors:
            if 0 <= t_nb < self.T:
                halo[t_nb] = self._optimizer.time_variant_params[t_nb][0].detach().cpu()
        return halo

    def _compute_local_block(self, frames, t_list, windowed):
        """Run device-0's frame block in the main process (it is worker 0).

        Mirrors _mp_worker_fn's Phase-1 compute above (CLAUDE.md, "production
        ↔ bench mirroring" — keep both in sync), on a single-device operator
        so all FP/BP stay on device 0.  Main already holds every variant
        param, so it builds its own neighbours — no halo injection needed.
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
        """One-step SPMD batch.

        Every rank computes its frame block; the θ-grad is all-reduced across
        ranks (main = rank 0); each rank steps.  Variant grads gather to main
        (tiny) so it keeps the full per-frame state for eval/save/output.
        """
        meta          = self._worker_meta
        frame_lists   = meta['frame_lists']
        worker_frames = meta['worker_frames']
        windowed = self.data_consistency_map_temporal_scope == 'windowed'

        # Every rank must join the same all_reduce collective each step, so all
        # workers get a task; each computes only its share of the sampled batch
        # (empty share → zero θ-grad contribution).  (Worker lists align with
        # frame_lists[1:].)
        active = list(range(len(worker_frames)))

        # ---- ship each worker its share, then compute device-0's share here ----
        for i in active:
            blk = set(worker_frames[i])
            share = [t for t in t_list if t in blk]
            halo = self._halo_for_worker(share) if windowed else {}
            self._worker_task_qs[i].put(('step', halo, share))

        main_g_inv, all_losses, _main_fr, all_frame_data = \
            self._compute_local_block(frame_lists[0], t_list, windowed)

        # ---- all-reduce θ-grad across all ranks (rank 0 = main) ----
        if self._has_inv:
            gflat = main_g_inv
            if self._use_nccl:
                dist.all_reduce(gflat, op=dist.ReduceOp.SUM)
            self.set_time_invariant_grad_flat(gflat)

        # ---- collect workers' variant grads / losses / DDS frame_data ----
        all_vgrads = {}
        for i in active:
            _, variant_grads, frame_losses, frame_data = self._worker_result_qs[i].get()
            all_losses.update(frame_losses)
            all_vgrads.update(variant_grads)
            all_frame_data.update(frame_data)

        # Worker frames' variant grads (main's own block grads already set).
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

        # ---- main steps (θ all-reduced + all φ); no-inv already stepped ----
        if self._has_inv:
            self._apply_invariant_regularizer()
            self._opt_vars = self._optimizer.step()

        return float(np.mean([all_losses[t] for t in t_list]))
