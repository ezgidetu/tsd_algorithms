from abc import ABC, abstractmethod
from multiprocessing.shared_memory import SharedMemory
import torch.multiprocessing as _mp
import importlib
import os

import numpy as np
import torch


from tomosipo_dynamic.DynamicData import dynamic_data, is_dynamic_data
from tsd_algorithms.prior import ZeroPrior, TemporalPrior
from tsd_algorithms.optim import TSDOptimizer, AdamTSDOptimizer


# ---------------------------------------------------------------------------
# Worker process function (module-level so it is picklable under 'spawn')
# ---------------------------------------------------------------------------
#
# Design
# ------
# Each worker owns a contiguous slice of frames (round-robin assignment).
# It keeps its own GPU-resident copies of ALL time-invariant params (e.g. x)
# and the variant params for its assigned frames (e.g. motion_params[my_frames]).
#
# x and motion_params are synced from SHM *once* at startup.
# After that they evolve in lock-step with the main process via gradient updates.
#
# CUDA IPC gradient exchange (no SHM for gradients):
#
#   Phase 1  ('compute')
#     - zero_grad; run update_frame for each assigned frame
#     - put (device_id, g_inv_gpu, variant_grads_cpu, frame_losses) in result_q
#       (PyTorch ForkingPickler handles CUDA IPC — no D2H, no SHM write)
#
#   Phase 2  ('apply', total_grad_tensor)
#     - receive from task_q (IPC-mapped GPU tensor from main's device)
#     - .to(dev) — GPU-to-GPU via PCIe P2P or system-memory staging
#     - set as time_invariant_grads[0]; call optimizer.step()
#
# Because all workers start from the same initial x and apply identical
# total_grad each step, their x_local copies remain bit-identical to
# the main process's x at all times.  No per-step x broadcast is needed.
#
# Expected IPC overhead (4 GPUs, 504 MB volume, PCIe without NVLink):
#   Phase 1:  4 workers compute concurrently, then put GPU tensor in result_q
#             main receives 4 tensors, launches concurrent H2D to GPU 0
#             using separate CUDA streams → all 4 PCIe links run in parallel
#             → ~40 ms (one-link bottleneck) vs ~280 ms SHM path
#   Phase 2:  main puts total_grad in 4 task_qs; workers receive and
#             do concurrent .to(dev) on their own PCIe links → ~40 ms
#   Total IPC overhead: ~80 ms vs ~440 ms SHM path
# ---------------------------------------------------------------------------

def _mp_worker_fn(init_dict, task_q, result_q):
    """
    Persistent worker — one per GPU.

    SHM layout (one-time init only)
    ----------
    inv_shm        (inv_numel,)       main → workers  ONE-TIME init
    var_shm        (var_numel,)       main → workers  ONE-TIME init
    y_shm          (T, *proj_shape)   constant        one-time init

    Gradient exchange uses CUDA IPC via torch.multiprocessing queues.
    Result tuple: (device_id, grad_x_send_buf, variant_grads, frame_losses)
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
    config_worker.gpu_num     = device_id   # needed by TDDIPAlgorithm.__init__
    config_worker.istest      = False
    config_worker.batch_size  = A_worker.num_bins   # global T, not local slice
    config_worker.save_period = 10_000_000

    mod       = importlib.import_module(init_dict['algo_cls_module'])
    algo_cls  = getattr(mod, init_dict['algo_cls_name'])

    # Detect whether algo_cls.__init__ expects a `model` module argument
    # (e.g. TDDIPAlgorithm). If so, import the model module by name and
    # pass it — all without any algorithm-specific code in subclasses.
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

    # ------------------------------------------------------------------
    # One-time init: sync invariant params and variant tensors from SHM → GPU.
    # Uses the flat-param interface so this works for both a single volume
    # (MIRT) and a collection of NN weight tensors (TDDIP) without any
    # algorithm-specific code here.
    # ------------------------------------------------------------------
    inv_cpu = torch.from_numpy(np.array(inv_arr, dtype=np.float32))
    algo.set_time_invariant_params_flat(inv_cpu.to(dev))
    torch.cuda.synchronize(dev)

    if var_numel > 0:
        var_cpu = torch.from_numpy(np.array(var_arr[:var_numel], dtype=np.float32))
        algo.set_time_variant_params_flat(var_cpu)
        torch.cuda.synchronize(dev)

    # Release SHM handles (init data fully consumed; main owns/unlinks them)
    for shm in (y_shm, inv_shm, var_shm):
        shm.close()

    # Persistent GPU send buffer for Phase 1 gradient IPC — sized to hold the
    # flat invariant gradient (one volume for MIRT, all NN grads for TDDIP).
    # Re-using the same allocation avoids per-step cudaMalloc/free and the
    # associated IPC cleanup races that prevent empty_cache() from working.
    grad_x_send_buf = torch.zeros(inv_numel, device=dev, dtype=torch.float32)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    while True:
        task = task_q.get()
        if task is None:            # shutdown
            break

        # ---- Phase 1: compute gradients --------------------------------
        if task == 'compute':
            algo._optimizer.zero_grad()
            # Do NOT call empty_cache() here.  A global flush would evict the
            # NN activation cache (~1.2 GB for TDDIP) that was built by the
            # previous Phase 1's last backward and is still warm in the
            # caching allocator.  Evicting it forces a cold cudaMalloc on
            # frame 0 of this Phase 1 (~10 s overhead for Net3D at 128³).
            # Equally, there is no per-frame empty_cache() inside update_frame
            # (disabled via `if False`): tomosipo uses PyTorch's caching
            # allocator for ASTRA I/O buffers, so sinogram blocks stay warm
            # and are reused cheaply without any driver-level cudaMalloc.
            frame_losses = {}
            for t in my_frames:
                x_t = algo._generate_xt_for_frame(t, requires_grad=True)
                pred_t, grad_x_t = algo.backward_upstream_grad(x_t, t)
                algo.backward_downstream_grad(x_t, grad_x_t, t)
                if isinstance(algo.prior, TemporalPrior):
                    algo._x_cache[t] = x_t.detach() if isinstance(x_t, torch.Tensor) else x_t
                frame_losses[t] = algo.data_loss(pred_t, t)

            # Synchronize before reading gradients — needed for correctness,
            # ensures all GPU work for all frames is complete before D2H copy.
            torch.cuda.synchronize(dev)

            # Collect invariant gradient and copy into the persistent send
            # buffer.  zero_grad releases p.grad / time_invariant_grads; no
            # empty_cache is called at any point so the activation cache and
            # sinogram blocks stay warm in the caching allocator for the next
            # Phase 1.
            g_flat = algo.get_time_invariant_grad_flat()
            grad_x_send_buf.copy_(g_flat)
            del g_flat
            algo._optimizer.zero_grad(set_to_none=True)

            # Variant grads: small (T × n_mp floats) — send as CPU tensors.
            # For algorithms with no variant grads (e.g. TDDIP where z is not
            # tracked through time_variant_grads), skip collection entirely.
            variant_grads = {}
            if algo._optimizer.time_variant_grads:
                for t in my_frames:
                    g_var = algo._optimizer.time_variant_grads[t]
                    if g_var is not None and len(g_var) > 0 and g_var[0] is not None:
                        variant_grads[t] = g_var[0].detach().cpu()
                    else:
                        variant_grads[t] = None

            result_q.put((device_id, grad_x_send_buf, variant_grads, frame_losses))

        # ---- Phase 2: apply total gradient update ----------------------
        elif isinstance(task, tuple) and task[0] == 'apply':
            _, total_grad_ipc = task

            # Move total_grad from main's device to this worker's device.
            # GPU-to-GPU via PCIe (or NVLink if available); uses PyTorch's
            # caching allocator so no cudaMalloc on the hot path.
            total_grad_local = total_grad_ipc.to(dev)
            torch.cuda.synchronize(dev)

            # Install the all-reduced gradient and step the optimizer.
            # set_time_invariant_grad_flat writes both time_invariant_grads[i] (for
            # SimpleGDOptimizer) and p.grad (for AdamTSDOptimizer) so both
            # optimizer types work without any algorithm-specific logic.
            algo.set_time_invariant_grad_flat(total_grad_local)
            algo._optimizer.step()
            torch.cuda.synchronize(dev)

            # Release the grad tensor references.
            # Do NOT call empty_cache() here: it would evict warm tensors from
            # PyTorch's caching allocator (e.g. Net3D activations ~1.2 GB),
            # forcing cold cudaMalloc on frame 0 of the next Phase 1.
            algo._optimizer.time_invariant_grads[0] = None
            del total_grad_local, total_grad_ipc

            result_q.put(device_id)


# ---------------------------------------------------------------------------
# TSDAlgorithm base class
# ---------------------------------------------------------------------------

class TSDAlgorithm(ABC):
    def __init__(
            self,
            A,
            y,
            *,
            prior=None,
            variant_prior=None,
            invariant_prior=None,
            data_loss=None,
            optimizer,
            config=None,
        ):

            self._A = A
            self._y = y
            self.T = A.num_bins

            self._config = config
            self.device = getattr(
                self._config, "device",
                torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            )
            self.B = getattr(self._config, "batch_size", A.num_bins)

            if isinstance(self._y, torch.Tensor):
                self.backend = "torch"
                if self._y.device.type == "cpu" and not self._y.is_pinned():
                    self._y = self._y.pin_memory()
            elif isinstance(self._y, np.ndarray):
                self.backend = "numpy"
            else:
                raise TypeError(
                    f"Unsupported data type for y: {type(self._y)!r}. "
                    "Expected torch.Tensor or np.ndarray."
                )

            # Auto-wrap plain torch optimizers so the rest of the framework
            # always works with a TSDOptimizer
            if (isinstance(optimizer, torch.optim.Optimizer)
                    and not isinstance(optimizer, TSDOptimizer)):
                optimizer = AdamTSDOptimizer.from_optimizer(optimizer)
            self._optimizer = optimizer
            self._opt_vars = {}
            self.is_torch = self.backend == "torch"
            self.no_grad_ctx = torch.no_grad()

            self.prior = prior if prior is not None else ZeroPrior()
            self.variant_prior = variant_prior
            self.invariant_prior = invariant_prior
            self._data_loss_fn = data_loss
            self.loss_history = []

            self._x_cache = {}

            # Multi-GPU worker state (populated lazily on first update_batch)
            self._workers    = None
            self._shm_blocks = []

    # ---------- subclass interface ----------

    @abstractmethod
    def generate_xt(self, t, requires_grad=False):
        raise NotImplementedError

    def set_eval_mode(self):
        pass

    # ---------- flat parameter interface (used by multi-GPU protocol) ----------
    # Default implementations work for any algorithm whose learnable state is
    # fully described by self._optimizer.time_invariant_params and
    # self._optimizer.time_variant_params.  Subclasses do NOT need to override.

    def get_time_invariant_params_flat(self) -> torch.Tensor:
        """All time-invariant parameters as a single flat GPU tensor."""
        return torch.cat([p.data.flatten()
                          for p in self._optimizer.time_invariant_params])

    def set_time_invariant_params_flat(self, flat: torch.Tensor):
        """Load a flat tensor into time-invariant parameters (worker init)."""
        offset = 0
        for p in self._optimizer.time_invariant_params:
            n = p.numel()
            p.data.copy_(flat[offset:offset + n].view_as(p))
            offset += n

    def get_time_invariant_grad_flat(self) -> torch.Tensor:
        """Collect time-invariant gradients as a single flat GPU tensor.

        Delegates to optimizer.get_time_invariant_grads() so each optimizer
        type returns gradients from the correct location (explicit grad buffer
        for SimpleGDOptimizer, p.grad for AdamTSDOptimizer).
        """
        grads = []
        for g, p in zip(self._optimizer.get_time_invariant_grads(),
                        self._optimizer.time_invariant_params):
            grads.append((g if g is not None else torch.zeros_like(p.data)).flatten())
        return torch.cat(grads)

    def set_time_invariant_grad_flat(self, flat: torch.Tensor):
        """Install all-reduced gradient into the optimizer before step().

        Writes into both time_invariant_grads[i] (for SimpleGDOptimizer) and
        p.grad (for AdamTSDOptimizer).
        """
        offset = 0
        for i, p in enumerate(self._optimizer.time_invariant_params):
            n = p.numel()
            g = flat[offset:offset + n].view_as(p).clone()
            self._optimizer.time_invariant_grads[i] = g
            p.grad = g
            offset += n

    def get_time_variant_params_flat(self):
        """All time-variant parameters as a single flat CPU tensor (one-time SHM sync)."""
        parts = []
        for p_list in self._optimizer.time_variant_params:
            for p in p_list:
                if isinstance(p, torch.Tensor):
                    parts.append(p.detach().cpu().flatten())
        return torch.cat(parts) if parts else None

    def set_time_variant_params_flat(self, flat: torch.Tensor):
        """Load flat CPU tensor into time-variant parameters (worker init)."""
        offset = 0
        for p_list in self._optimizer.time_variant_params:
            for p in p_list:
                if isinstance(p, torch.Tensor):
                    n = p.numel()
                    p.data.copy_(flat[offset:offset + n].view_as(p).to(p.device))
                    offset += n

    # ---------- multi-GPU worker management ----------

    def _setup_workers(self):
        """Spawn one persistent worker process per GPU.

        Workers receive one-time init data via POSIX SHM, then exchange 
        gradients each step via CUDA IPC through torch.multiprocessing queues.
        """
        ctx = _mp.get_context('spawn')

        n_gpus    = len(self._A._devices)
        T         = self._A.num_bins

        # Flatten ALL time-invariant params into one vector (works for both a
        # single volume tensor and a collection of NN weight tensors).
        inv_flat  = self.get_time_invariant_params_flat()
        inv_numel = inv_flat.numel()

        # Variant params: motion_params (MIRT) or z (TDDIP), detected by name.
        var_flat  = self.get_time_variant_params_flat()
        var_numel = var_flat.numel() if var_flat is not None else 0

        y_cpu = self._y if isinstance(self._y, torch.Tensor) else torch.as_tensor(self._y)
        if y_cpu.is_cuda:
            y_cpu = y_cpu.cpu()
        y_np    = np.array(y_cpu, dtype=np.float32)
        y_shape = tuple(y_np.shape)
        y_numel = int(y_np.size)

        # --- allocate one-time init SHM ---
        def _alloc(numel):
            shm = SharedMemory(create=True, size=max(int(numel * 4), 1))
            self._shm_blocks.append(shm)
            return shm

        inv_shm = _alloc(inv_numel)
        var_shm = _alloc(max(var_numel, 1))
        y_shm   = _alloc(y_numel)

        # Write initial state into SHM
        inv_arr = np.ndarray((inv_numel,),         dtype=np.float32, buffer=inv_shm.buf)
        var_arr = np.ndarray((max(var_numel, 1),), dtype=np.float32, buffer=var_shm.buf)
        y_arr   = np.ndarray(y_shape,              dtype=np.float32, buffer=y_shm.buf)

        inv_arr[:] = inv_flat.detach().cpu().numpy()
        if var_flat is not None:
            var_arr[:var_numel] = var_flat.numpy()
        y_arr[:] = y_np

        # Extract picklable config — save ALL fields so subclass __init__
        # (e.g. TDDIPAlgorithm) receives its full config namespace.
        import pickle as _pickle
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

        # Round-robin frame assignment
        frame_lists = [[] for _ in range(n_gpus)]
        for t in range(T):
            frame_lists[t % n_gpus].append(t)

        algo_cls  = type(self)
        A_kwargs  = self._A.get_init_args()
        proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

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
        # backup/restore of inv_params in _multi_gpu_batch.  The backup D2H
        # (GPU → pinned) is issued non-blocking before signalling workers and
        # completes (~50 ms for 512 MB) long before they finish (~1.75 s).
        # The restore H2D (pinned → GPU) is issued non-blocking on a dedicated
        # stream after collecting results so it overlaps with the reduce step
        # (~193 ms), eliminating ~600 ms of blocking copies from phase1.
        inv_params_now = self._optimizer.time_invariant_params
        self._inv_param_shapes = [tuple(p.data.shape) for p in inv_params_now]
        self._inv_param_numels = [p.data.numel()       for p in inv_params_now]
        self._inv_backup_pinned = torch.empty(inv_numel, dtype=torch.float32,
                                              pin_memory=True)
        self._inv_restore_stream = torch.cuda.Stream(device=self.device)

        for w, dev_id in enumerate(self._A._devices):
            # ctx.SimpleQueue() uses ForkingPickler (patched by torch.multiprocessing
            # to support CUDA IPC) so CUDA tensors are transferred via IPC handles.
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

            proc = ctx.Process(target=_mp_worker_fn,
                               args=(init_dict, task_q, result_q),
                               daemon=True)
            proc.start()
            self._workers.append(proc)
            self._worker_task_qs.append(task_q)
            self._worker_result_qs.append(result_q)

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
        for shm in self._shm_blocks:
            try: shm.close(); shm.unlink()
            except Exception: pass
        self._workers    = None
        self._shm_blocks = []

    def __del__(self):
        try:
            self._teardown_workers()
        except Exception:
            pass

    # ---------- core per-frame methods ----------

    def update_frame(self, t):
        x_t = self._generate_xt_for_frame(t, requires_grad=True)
        # NOTE: do NOT call empty_cache() between frames.
        #
        # tomosipo's TorchLink allocates ASTRA's input/output buffers (y_t,
        # pred_t, residual, grad_x_t) via tensor.new_empty() — PyTorch's own
        # caching allocator — NOT raw cudaMalloc.  ASTRA's only raw CUDA memory
        # is internal texture arrays allocated via cudaMallocArray (a separate
        # pool, unaffected by the caching allocator).
        #
        # Calling empty_cache() here evicts ~170 MB of sinogram-shaped blocks
        # (freed by the previous frame's backward_upstream_grad) from PyTorch's
        # cache back to the CUDA driver, then backward_upstream_grad immediately
        # re-cudaMalloc()s the same amount.  Each eviction+realloc round-trip
        # costs 0.3–0.6 s on a 16 GB GPU, making every frame ~1.5 s instead of
        # ~0.5 s and reducing 4-GPU speedup from ~3.7× to ~1.4×.
        #
        # Leave the sinogram blocks in cache; they will be reused immediately by
        # the next call to backward_upstream_grad (warm PyTorch allocation = 0 s).
        pred_t, grad_x_t = self.backward_upstream_grad(x_t, t)
        self.backward_downstream_grad(x_t, grad_x_t, t)
        if isinstance(self.prior, TemporalPrior):
            self._x_cache[t] = x_t.detach() if isinstance(x_t, torch.Tensor) else x_t
        return self.data_loss(pred_t, t)

    def _generate_xt_for_frame(self, t, requires_grad=False):
        x_t    = self.generate_xt(t, requires_grad=requires_grad)
        target = self._A.device_for(t)
        if isinstance(x_t, torch.Tensor) and str(x_t.device) != target:
            x_t = x_t.to(target)
        return x_t

    # ---------- batch helpers ----------

    def _single_gpu_batch(self, t_list):
        losses = {t: self.update_frame(t) for t in t_list}
        return sum(losses.values()) / max(1, len(t_list))

    def _multi_gpu_batch(self, t_list):
        """Two-phase multi-GPU gradient exchange."""
        meta        = self._worker_meta
        frame_lists = meta['frame_lists']

        # Determine which workers have assigned frames in t_list
        active_workers = set()
        for w, frames in enumerate(frame_lists):
            if any(t in t_list for t in frames):
                active_workers.add(w)

        # ---- Phase 1: signal workers to compute ----
        # Offload main's invariant params to CPU while workers run.
        # Worker 0 shares GPU 0 with main; without this, GPU 0 carries two full
        # copies of the invariant params (main's + worker 0's) simultaneously.
        # For TDDIP at 512³ this causes ASTRA's cudaMallocArray to OOM because
        # the two NN copies leave insufficient contiguous memory for the 512 MB
        # texture array. For MIRT it saves 512 MB (the volume) on GPU 0.
        #
        # Async backup/restore (hides latency vs old blocking clone+copy):
        #   D2H: launched non-blocking to pre-pinned buffer before signalling
        #        workers; DMA (~50 ms for 512 MB) completes during their compute
        #        (~1.75 s) — zero wall-clock cost.
        #   H2D: launched non-blocking on a dedicated stream after workers finish;
        #        overlaps with the reduce step (~193 ms) — also zero net cost.
        inv_params  = self._optimizer.time_invariant_params
        inv_numels  = self._inv_param_numels   # saved at _setup_workers time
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

        # Collect results — each is (device_id, g_inv_gpu, variant_grads, frame_losses)
        worker_results = []
        for w in sorted(active_workers):
            worker_results.append(self._worker_result_qs[w].get())

        # D2H is long done (workers took ~1.75 s; DMA took ~50 ms).
        # Launch async H2D restore on dedicated stream so it overlaps with reduce.
        with torch.cuda.stream(self._inv_restore_stream):
            inv_restored_flat = self._inv_backup_pinned.to(self.device,
                                                           non_blocking=True)

        # ---- GPU reduce: concurrent P2P copies via separate CUDA streams ----
        # Each worker's gradient is copied to self.device in its own stream so
        # all N PCIe/NVLink transfers happen in parallel.  This avoids the
        # N×serial-transfer cost that caused the 4-GPU regression.
        #
        # Memory guard: if concurrent peak (N × inv_numel × 4 bytes) would
        # exceed 512 MiB on self.device, fall back to sequential to avoid OOM.
        # This protects MIRT-scale volumes (504 MiB each) while letting TDDIP
        # (small NN grads, typically < 100 MiB) use the concurrent path.
        all_losses = {}
        all_vgrads = {}

        grads_to_reduce = []
        for (_, g_inv_gpu, variant_grads, frame_losses) in worker_results:
            all_losses.update(frame_losses)
            all_vgrads.update(variant_grads)
            if g_inv_gpu is not None:
                grads_to_reduce.append(g_inv_gpu)
        del worker_results

        n_grads   = len(grads_to_reduce)
        peak_mb   = (n_grads * meta['inv_numel'] * 4) / (1024 ** 2)
        concurrent = peak_mb <= 512.0

        if concurrent and n_grads > 1:
            # Launch all P2P copies simultaneously on dedicated streams, then
            # synchronise and accumulate on the default stream.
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
            # Sequential fallback: keeps peak at 2 × inv_numel on self.device.
            total_grad = None
            for g_ipc in grads_to_reduce:
                g = g_ipc.to(self.device, copy=True)
                if total_grad is None:
                    total_grad = g
                else:
                    total_grad.add_(g)
                    del g

        # Wait for async H2D restore (started above), then assign params back.
        # Restore is typically done by now (H2D ~50 ms < reduce ~193 ms).
        torch.cuda.current_stream(self.device).wait_stream(self._inv_restore_stream)
        offset = 0
        for p, shape, n in zip(inv_params, inv_shapes, inv_numels):
            p.data = inv_restored_flat[offset:offset + n].view(shape)
            offset += n
        del inv_restored_flat

        # Install all-reduced invariant gradient for main's optimizer.step().
        if total_grad is not None:
            self.set_time_invariant_grad_flat(total_grad)
        if self._optimizer.time_variant_grads:
            for t, g_cpu in all_vgrads.items():
                if g_cpu is not None:
                    self._optimizer.time_variant_grads[t] = [g_cpu.to(self.device)]

        # ---- Phase 2: send total_grad to workers via CUDA IPC ----
        for w in active_workers:
            self._worker_task_qs[w].put(('apply', total_grad))
        for w in active_workers:
            self._worker_result_qs[w].get()

        # Release IPC handles only after Phase 2 completes — workers must finish
        # their P2P copies before we release CUDA IPC reference counts on
        # grad_x_send_buf, or CUDA may issue synchronization on source devices
        # that interferes with ASTRA cudaMalloc on the next step.
        del grads_to_reduce

        avg_loss = float(np.mean([all_losses[t] for t in t_list]))
        return avg_loss

    def _optimizer_step(self):
        self._opt_vars = self._optimizer.step()

    # ---------- multi-GPU dispatch ----------

    def update_batch(self, t_indices):
        """
        Run one gradient-accumulation batch.

        Two-phase multi-GPU protocol
        ----------------------------
        Phase 1 ('compute'):  workers run update_frame for their frames,
                              put GPU grad_x tensor in result_q via CUDA IPC.
        Main receives, reduces on GPU using concurrent streams (no SHM reads).
        Phase 2 ('apply', total_grad): main sends GPU tensor via task_q CUDA IPC;
                              workers do P2P copy and call optimizer.step().
        """
        if isinstance(t_indices, torch.Tensor):
            t_list = t_indices.tolist()
        else:
            t_list = list(np.asarray(t_indices).tolist())
        t_list = [int(t) for t in t_list]

        if len(self._A._devices) == 1:
            return self._single_gpu_batch(t_list)

        if self._workers is None:
            self._setup_workers()
        return self._multi_gpu_batch(t_list)

    # ---------- downstream gradient ----------

    def backward_downstream_grad(self, x_t, grad_x_t, t):
        grads_variant = [grad_x_t]
        if self.variant_prior is not None and isinstance(self._optimizer, TSDOptimizer):
            p_t = self._optimizer.time_variant_params[t]
            if p_t:
                g_phi = self.variant_prior.grad_phi_k(p_t[0], t, self)
                grads_variant = [grad_x_t + g_phi]
        self._optimizer.accumulate_grad(t, grads_invariant=[], grads_variant=grads_variant)
        fb = getattr(self._optimizer, 'frame_buf', None)
        if fb is not None:
            fb[t].copy_(x_t)

    def backward_upstream_grad(self, x_t, t):
        A_t = self._A[t]
        dev = self._A.device_for(t) if self.is_torch else None
        y_t = self._y[t].to(dev, non_blocking=True) if self.is_torch else self._y[t]

        with self.no_grad_ctx:
            pred_t   = A_t(x_t)
            residual = pred_t - y_t
            grad_data = A_t.T(residual)
            grad_data *= (2.0 / self.B)

            grad_prior = self.prior.grad_x_t(x_t=x_t, t=t, algo=self)
            # In-place add to avoid allocating a new volume-shaped tensor.
            # grad_prior is 0.0 (scalar) when the prior short-circuits; no-op then.
            if isinstance(grad_prior, torch.Tensor) or grad_prior != 0.0:
                grad_data.add_(grad_prior)
            grad_x_t = grad_data
        return pred_t, grad_x_t

    def data_loss(self, pred_t, t):
        dev = self._A.device_for(t) if self.is_torch else None
        y_t = self._y[t].to(dev, non_blocking=True) if self.is_torch else self._y[t]

        if self._data_loss_fn is not None:
            if self.is_torch:
                return float(self._data_loss_fn(
                    pred_t.unsqueeze(0), y_t.unsqueeze(0)
                ).detach().item())
            return float(self._data_loss_fn(pred_t, y_t))

        if self.is_torch:
            diff = pred_t - y_t
            return float(torch.mean(diff * diff).detach().item())

        diff = pred_t - y_t
        return float(np.mean(diff * diff, dtype=np.float64))

    def total_loss(self, pred_t, x_t, t):
        return self.data_loss(pred_t, t) + float(self.prior.loss_x_t(x_t=x_t, t=t, algo=self))

    # ---------- drivers ----------

    def get_opt_vars(self):
        return self._opt_vars

    def get_x_dyn(self):
        return dynamic_data(
            geometry=self._A.time_stacked_volume_geometry,
            frame_fn=lambda t: self.generate_xt(t, requires_grad=False),
        )

    def run(self, num_steps):
        for step_num in range(num_steps):
            self.step(step_num)
        return self.get_x_dyn(), self.get_opt_vars()

    def _select_indices(self):
        is_bc = getattr(self._config, "is_batch_consistent_stepping", False)

        if is_bc:
            anchor = (
                torch.randint(0, self.T, (1,), device=self.device).item()
                if self.is_torch
                else int(np.random.randint(0, self.T))
            )
            start = min(anchor, self.T - self.B)
            end   = min(start + self.B, self.T)
            return (torch.arange(start, end, device=self.device) if self.is_torch
                    else np.arange(start, end, dtype=np.int64))

        if self.is_torch:
            return torch.randint(0, self.T, (self.B,), device=self.device)
        return np.random.randint(0, self.T, size=(self.B,), dtype=np.int64)

    def step(self, step_num):
        t_idx = self._select_indices()

        self._optimizer.zero_grad()
        avg_loss = float(self.update_batch(t_idx))

        # Invariant prior gradient (applied after workers have computed theirs)
        if self.invariant_prior is not None and isinstance(self._optimizer, TSDOptimizer):
            p_inv = self._optimizer.time_invariant_params
            if p_inv:
                g_theta = self.invariant_prior.grad_theta(p_inv[0], self)
                self._optimizer.accumulate_grad(0, grads_invariant=[g_theta],
                                                grads_variant=[])
                # Ensure p.grad is in sync for AdamTSDOptimizer after prior add.
                if self._optimizer.time_invariant_grads[0] is not None:
                    existing = self.get_time_invariant_grad_flat()
                    self.set_time_invariant_grad_flat(existing)

        # Main process applies optimizer step.
        # For multi-GPU: time_invariant_grads[0] = total_grad (set in update_batch),
        #                time_variant_grads[t]   = worker grads (set in update_batch).
        # Workers already applied the same step in Phase 2, keeping x in sync.
        self._optimizer_step()

        self.loss_history.append(avg_loss)
        self.log_status(step_num, avg_loss)
        return avg_loss, t_idx

    def evaluate(self, x_gt=None, metric_fn=None):
        self.set_eval_mode()

        with self.no_grad_ctx:
            if is_dynamic_data(x_gt):
                def frame_fn(t):
                    xt = self.generate_xt(t, requires_grad=False)
                    return xt.detach().cpu().numpy() if self.is_torch else xt
                recon = dynamic_data(geometry=x_gt.geometry, frame_fn=frame_fn)
                if metric_fn is None:
                    return recon, None
                return recon, metric_fn(recon, x_gt, T=self.T, algo=self)

            frames = [self.generate_xt(t, requires_grad=False) for t in range(self.T)]
            recon  = (torch.stack(frames, dim=0) if self.is_torch
                      else np.stack(frames, axis=0))

            if x_gt is None:
                print("Ground truth not provided. Skipping metric computation.")
                return recon, None
            if metric_fn is None:
                return recon, None
            return recon, metric_fn(recon, x_gt, T=self.T, algo=self)

    def log_status(self, step, loss):
        if step % getattr(self._config, "save_period", 20) == 0:
            print(f"[Step {step}] Loss: {loss:.4f}")
