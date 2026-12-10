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
import contextlib
import importlib
import inspect
import os
import pickle
import queue
import socket
import sys
import traceback
import warnings
import weakref

import numpy as np
import torch

from tomosipo_dynamic.DynamicData import is_dynamic_data

# How long main waits on a worker's result before checking that it is still
# alive.  A liveness poll interval, not a deadline on the step itself — a
# worker that is merely slow keeps being waited on.
_RESULT_POLL_S = 5.0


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


def _unlink_shm(blocks):
    """Release the init segments.  Never raises — also runs from a finalizer.

    These are theta-sized (hundreds of MB), and an unlinked-but-never-released
    segment survives the process in /dev/shm, so this must run even when the
    engine is never closed explicitly.
    """
    while blocks:
        shm = blocks.pop()
        try:
            shm.close()
            shm.unlink()
        except Exception:
            pass


def _worker_boot(init_dict):
    """Rebuild the solver for one worker rank; returns (algo, dev, has_inv, use_nccl).

    Sets init_dict['ready_evt'] once the solver is up and before joining the
    NCCL rendezvous; _setup_workers waits on those.  It has to be an Event and
    not a queue message: a queue put only buffers, and its feeder thread never
    runs once this process blocks in init_process_group holding the GIL, so
    main would wait forever for a report that was already written.  Event.set()
    posts synchronously on this thread.

    has_inv matches MultiGPUEngine._has_inv in the main process, so the two
    sides of a mirrored branch read the same way round.

    Shared verbatim by _mp_worker_fn and the bench worker (algo_bench.py) so the
    two cannot drift.
    """
    sys.path.insert(0, init_dict['project_root'])

    device_id = init_dict['device_id']
    inv_numel = init_dict['inv_numel']
    var_numel = init_dict['var_numel']
    h_numel   = init_dict['h_numel']
    y_shape   = tuple(init_dict['y_shape'])
    has_inv   = (inv_numel > 0)           # False for DDS / CG-based algorithms

    # --- one-time init data, read out of SHM and detached from it ---
    y_np   = _read_shm(init_dict['y_shm_name'], int(np.prod(y_shape))).reshape(y_shape)
    inv_np = _read_shm(init_dict['inv_shm_name'], inv_numel)
    var_np = _read_shm(init_dict['var_shm_name'], var_numel) if var_numel else None
    h_np   = _read_shm(init_dict['h_shm_name'], h_numel) if h_numel else None

    # --- reconstruct operator and algorithm on this GPU ---
    dev = torch.device(f'cuda:{device_id}')
    torch.cuda.set_device(device_id)   # bind this rank's default device (NCCL uses it)
    A_cls = getattr(importlib.import_module(init_dict['A_cls_module']), init_dict['A_cls_name'])
    A_worker = A_cls(**init_dict['A_init_args'], devices=[device_id])
    y_tensor = torch.from_numpy(y_np).pin_memory()

    config_worker = SimpleNamespace(**init_dict['config_dict'])
    config_worker.device      = dev
    config_worker.gpu_num     = device_id   # needed by TSDAlgorithm.__init__
    config_worker.istest      = False
    config_worker.active_set_size = init_dict['active_set_size']   # global B, not local slice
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
    # Every rank steps its own replica of theta, so a stateful optimizer (Adam
    # moments) has to start from main's state too.  Empty on a fresh run, it
    # only matters after load_state.
    if init_dict['opt_state'] is not None:
        algo._optimizer.load_state_dict(init_dict['opt_state'])

    # --- boot finished: check in with main before blocking in the rendezvous ---
    # Main cannot watch for a dead worker while it is itself blocked in
    # init_process_group, so anything that raises above this line has to be
    # reported while main is still listening — otherwise it stalls there for the
    # full NCCL timeout and reports that instead of the real failure.
    init_dict['ready_evt'].set()

    # --- join the NCCL group for the θ-grad all-reduce (has-θ algorithms, N>1) ---
    use_nccl = has_inv and init_dict['world_size'] > 1
    if use_nccl:
        os.environ['MASTER_ADDR'] = init_dict['master_addr']
        os.environ['MASTER_PORT'] = str(init_dict['master_port'])
        dist.init_process_group('nccl', rank=init_dict['rank'],
                                world_size=init_dict['world_size'])
    return algo, dev, has_inv, use_nccl


def _collect_frames(optimizer, frames):
    """This rank's per-frame parameters, for main's one-off gather.

    The no-theta path leaves phi_t on the rank that computed it, so this is how
    main assembles the full sequence when it is finally wanted.
    """
    return {int(t): optimizer.time_variant_params[int(t)][0].detach().cpu().clone()
            for t in frames}


def _variant_grads(optimizer, frames):
    """This rank's per-frame variant grads, on CPU, for main's full state.

    φ_t is a handful of motion parameters per frame here (MIRT), or absent
    entirely (TD-DIP keeps no per-frame parameters), so this stays a queue
    transfer.  A method whose φ_t is image-sized, a dense deformation field
    say, would make this path far too expensive.
    """
    gvar = optimizer.get_time_variant_grads()
    if not gvar:
        return {}
    out = {}
    for t in frames:
        g_var = gvar[t]
        out[t] = (g_var[0].detach().cpu()
                  if g_var and len(g_var) > 0 and g_var[0] is not None else None)
    return out


def _report_worker_error(init_dict, result_q):
    """Ship this rank's traceback to main as ('error', device_id, traceback).

    Main blocks on result_q, so a worker that dies without reporting hangs the
    whole run instead of failing it.  Shared with the bench worker
    (algo_bench.py) so the two report identically.
    """
    result_q.put(('error', init_dict['device_id'], traceback.format_exc()))


def _mp_worker_fn(init_dict, task_q, result_q):
    """Persistent worker — one per GPU, module-level so it is picklable under 'spawn'.

    Boot and step loop live in _worker_loop; this is only the error guard that
    turns a crash into a reported failure rather than a hang.

    Result tuple: (device_id, variant_grads, frame_losses, frame_data), or
    ('error', device_id, traceback) if this rank raised.
    """
    try:
        _worker_loop(init_dict, task_q, result_q)
    except Exception:
        _report_worker_error(init_dict, result_q)


def _worker_loop(init_dict, task_q, result_q):
    """Boot this rank, then serve one 'step' task per iteration until shutdown.

    Mirrors MultiGPUEngine._compute_local_block below, which runs the same
    per-step protocol for device 0 in the main process.  Keep both in sync.
    """
    algo, dev, has_inv, use_nccl = _worker_boot(init_dict)
    device_id = init_dict['device_id']

    while True:
        task = task_q.get()
        if task is None:            # shutdown
            break

        if isinstance(task, tuple) and task[0] == 'collect':
            result_q.put((device_id, _collect_frames(algo._optimizer, task[1])))
            continue

        if not (isinstance(task, tuple) and task[0] == 'step'):
            continue

        # batch_frames = this rank's share of the sampled batch (may repeat a
        # frame under with-replacement sampling; may be empty — the rank then
        # contributes a zero θ-grad but still joins the all-reduce).
        halo, batch_frames = task[1], task[2]
        algo._optimizer.zero_grad()

        if algo.is_windowed_batch:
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
        if not has_inv:
            # DDS: the per-frame CG step is local (no shared θ to reduce), so
            # this rank steps phi_t and advances its own h_t and keeps both.
            # Nothing is shipped per step — main collects the frames once, via
            # the 'collect' task, when the full sequence is actually wanted.
            # Returning them every step instead made the traffic grow with the
            # device count while the compute per rank shrank, which turned the
            # speedup over past two devices.
            algo._step_optimizer()
            algo.hidden_step(algo.current_state(), frame_results)
        else:
            variant_grads = _variant_grads(algo._optimizer, frame_results.keys())
            gflat = algo.get_time_invariant_grad_flat()
            if use_nccl:
                dist.all_reduce(gflat, op=dist.ReduceOp.SUM)
            algo.set_time_invariant_grad_flat(gflat)
            # R_theta is data-independent and theta is identical on every rank
            # here, so each rank adds it locally to the all-reduced gradient.
            # Applying it on main only (or before the reduce) would leave main's
            # theta and the workers' drifting apart step by step.
            algo._apply_invariant_regularizer()
            algo._step_optimizer()        # θ (all-reduced) + this block's φ
            torch.cuda.synchronize(dev)

        result_q.put((device_id, variant_grads, frame_losses, frame_data))


# ---------------------------------------------------------------------------
# MultiGPUEngine — worker management + per-step gradient exchange
# ---------------------------------------------------------------------------

class MultiGPUEngine:
    """Frame-parallel execution over GPUs for TSDAlgorithm.

    Used when every map is 'framewise' or 'windowed' (never 'global'); the
    dispatch decision itself lives in TSDAlgorithm.update_batch.  Workers
    spawn lazily on the first multi-GPU batch.
    """

    # Spawn target — bench subclasses point this at their instrumented worker.
    _worker_fn = staticmethod(_mp_worker_fn)

    # Lazily populated; class-level default so single-GPU runs never touch this.
    _workers = None

    # ---------- setup / teardown ----------

    def _split_frames(self, T, n_gpus):
        """Frame → GPU assignment: contiguous blocks when any map couples
        neighbouring frames (edges handled by _halo_for_worker), else
        round-robin."""
        coupled = any(scope != 'framewise' for scope in
                      (self.prior_map_temporal_scope,
                       self.data_consistency_map_temporal_scope,
                       self.hidden_step_temporal_scope))
        if not coupled:
            return [list(range(w, T, n_gpus)) for w in range(n_gpus)]

        if self.prior_map_temporal_scope != 'framewise':
            # A coupled Ψ is only defined on a whole chunk (for a pretrained
            # clip model, exactly its clip length), so the split has to be in
            # whole chunks or a rank would be handed a partial clip the model
            # cannot score.  Fewer chunks than devices simply leaves the extra
            # ranks empty, which the step protocol already allows.
            C = max(1, self.temporal_chunk_size)
            chunks = [list(range(s, min(s + C, T))) for s in range(0, T, C)]
            # Balanced and still contiguous: the first len(chunks) % n_gpus ranks
            # take one chunk more than the rest.  Dealing by a ceil-sized stride
            # instead would hand the early ranks a full share and leave the last
            # ones empty, which costs a round without buying anything.
            base, rem = divmod(len(chunks), n_gpus)
            blocks, c = [], 0
            for w in range(n_gpus):
                take = base + (1 if w < rem else 0)
                blocks.append([t for chunk in chunks[c:c + take] for t in chunk])
                c += take
            return blocks

        block = -(-T // n_gpus)  # ceil
        return [list(range(w * block, min((w + 1) * block, T)))
                for w in range(n_gpus)]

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
        var_name = self._publish_shm(var_np, var_numel)
        h_name   = self._publish_shm(h_np,   h_numel)
        y_name   = self._publish_shm(y_np.ravel(), y_np.size)
        # Unlink even if close() is never called and __del__ never fires.
        weakref.finalize(self, _unlink_shm, self._shm_blocks)

        A_kwargs    = self._A.get_init_args()
        config_dict = self._build_config_dict()
        opt_state   = self._optimizer.state_dict()
        proj_root   = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

        # Which rank computes which frames was dealt once at init and recorded
        # on the operator, so it is read back rather than re-derived here.
        # The main process doubles as rank 0: it computes devices[0]'s block
        # in-process through a single-device operator, built exactly the way
        # each worker builds its own (see _as_rank0).
        frame_lists   = self._A.frame_lists()
        self._A_local = type(self._A)(**A_kwargs, devices=[devices[0]])
        self._has_inv = inv_numel > 0

        # NCCL rendezvous for the θ-grad all-reduce (has-θ algorithms, N>1).
        # Main is rank 0 (it owns device-0's block), workers w are ranks 1..N-1.
        self._use_nccl = self._has_inv and n_gpus > 1
        master_addr    = '127.0.0.1'
        master_port    = _free_port()

        self._workers          = []
        self._worker_task_qs   = []
        self._worker_result_qs = []
        self._ready_evts       = []
        self._worker_meta = {
            'frame_lists':   frame_lists,
            'worker_frames': frame_lists[1:],   # aligned with the worker lists below
        }

        # Workers cover devices[1:]; devices[0]'s block is run by the main process.
        for w in range(1, n_gpus):
            init_dict = {
                'project_root':    proj_root,
                'device_id':       devices[w],
                'active_set_size': self.B,          # global B for grad normalization
                'A_init_args':     A_kwargs,
                'A_cls_module':    type(self._A).__module__,
                'A_cls_name':      type(self._A).__name__,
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
                'opt_state':       opt_state,
                'rank':            w,
                'world_size':      n_gpus,
                'master_addr':     master_addr,
                'master_port':     master_port,
            }
            # Results come back on a Queue (not SimpleQueue) so main can wait
            # with a timeout and check the worker is still alive — see
            # _await_result.  Tasks stay on a SimpleQueue: only the worker
            # blocks there, and it dies with main as a daemon.  The boot check-in
            # is an Event rather than a queue message, for the reason given in
            # _worker_boot; it rides in init_dict so it transfers by inheritance
            # like the queues do.
            task_q, result_q = ctx.SimpleQueue(), ctx.Queue()
            ready_evt = ctx.Event()
            init_dict['ready_evt'] = ready_evt
            proc = ctx.Process(target=self._worker_fn,
                               args=(init_dict, task_q, result_q),
                               daemon=True)
            proc.start()
            self._workers.append(proc)
            self._worker_task_qs.append(task_q)
            self._worker_result_qs.append(result_q)
            self._ready_evts.append(ready_evt)

        # Wait for every worker to report a finished boot.  Until this returns,
        # a worker that died on the way up is still detectable; past main's own
        # init_process_group below it is not.  A worker that died still gets its
        # traceback through: process teardown flushes the queue its error report
        # was written to, so _await_result finds it.
        for i, (evt, proc) in enumerate(zip(self._ready_evts, self._workers)):
            while not evt.wait(timeout=_RESULT_POLL_S):
                if not proc.is_alive():
                    self._await_result(i)   # raises with the worker's traceback
                    break

        # Main joins the group as rank 0 (blocks until all workers rendezvous).
        if self._use_nccl:
            os.environ['MASTER_ADDR'] = master_addr
            os.environ['MASTER_PORT'] = str(master_port)
            torch.cuda.set_device(devices[0])
            dist.init_process_group('nccl', rank=0, world_size=n_gpus)

    def _build_config_dict(self):
        """Serialise self._config into a picklable dict for worker processes."""
        config_dict = {}
        dropped = []
        for key, val in vars(self._config).items():
            try:
                pickle.dumps(val)
                config_dict[key] = val
            except Exception:
                dropped.append(key)
        if dropped:
            # Workers rebuild their config from this dict, so anything dropped
            # here is a field main has and they do not.  Harmless if nothing
            # reads it, silently divergent results if something does.
            warnings.warn(
                "multi-GPU: config fields are not picklable and will be missing "
                f"in the worker processes: {sorted(dropped)}",
                RuntimeWarning, stacklevel=2,
            )
        if hasattr(self._optimizer, 'lrinv'):
            config_dict.setdefault('lr_inv', self._optimizer.lrinv)
        if hasattr(self._optimizer, 'lrvar'):
            config_dict.setdefault('lr_var', self._optimizer.lrvar)
        return config_dict

    def close(self):
        """Shut the workers down and release their shared memory.

        Idempotent, so callers that want the GPUs and /dev/shm back at a known
        point can call it without worrying whether __del__ already ran.
        """
        self._teardown_workers()

    def _teardown_workers(self):
        """Best-effort shutdown; runs from __del__, so nothing here may raise."""
        if self._workers is None:
            _unlink_shm(getattr(self, '_shm_blocks', []))
            return
        for tq in self._worker_task_qs:
            try:
                tq.put(None)
            except Exception:
                pass
        for proc in self._workers:
            proc.join(timeout=10)
            if proc.is_alive():
                proc.terminate()
        if getattr(self, '_use_nccl', False) and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass
        _unlink_shm(getattr(self, '_shm_blocks', []))
        self._workers = None
        self._ready_evts = []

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
        is self.temporal_radius (widened at init to the widest required_temporal_radius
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

    def _compute_local_block(self, block_frames, t_list, windowed):
        """Run device-0's frame block in the main process (it is worker 0).

        Mirrors _worker_loop's compute above (keep both in sync), on a
        single-device operator so all FP/BP stay on device 0.  Main already
        holds every variant param, so it
        builds its own neighbours — no halo injection needed.  The single
        intended divergence from the worker is hidden_step; see the comment at
        the no-inv branch before restoring symmetry there.
        Returns (g_inv_flat | None, losses, frame_data).
        """
        block  = set(block_frames)
        frames = [t for t in t_list if t in block]   # this rank's share of the batch
        with self._as_rank0():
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
                self._step_optimizer()
                # Only eps has to travel.  Unlike a worker's frames, main's phi
                # is already current and on-device after step(), so it skips the
                # x_tilde GPU->CPU->GPU roundtrip a gather would do; the None
                # tells _fold_worker_results there is nothing to copy back.
                for t in frames:
                    r = fr.get(t)
                    frame_data[t] = (None, r.get("eps") if isinstance(r, dict) else None)
                # Deliberately no hidden_step here — the one asymmetry with the
                # worker.  A worker must advance its own frames' h_t locally
                # (main never receives them back), but main advances the whole
                # sequence once in TSDAlgorithm.step, after every rank's phi and
                # eps have been folded in.  Advancing main's own block here too
                # would double-increment DDS's frame_clock, skipping a
                # tau level and desynchronizing _ddim_noise from the workers.
        return g_inv, losses, frame_data

    @contextlib.contextmanager
    def _as_rank0(self):
        """Run a block as rank 0's worker.

        Every worker holds a single-device operator for its own GPU and does
        all its work there, including the neighbour frames it generates as a
        halo.  Inside this block the main process does the same for
        devices[0].  Outside it, self._A is the full operator again, which is
        what dispatch, routing and a mid-run rebin act on.
        """
        saved, self._A = self._A, self._A_local
        try:
            yield
        finally:
            self._A = saved

    def _fold_worker_results(self, t_list, all_vgrads, all_losses, all_frame_data):
        """Fold the workers' returns into main's state so it holds the full
        per-frame sequence for eval/save/output."""
        # Worker frames' variant grads (main's own block grads are already set).
        # No-inv ranks stepped phi themselves, so there is nothing to fold there.
        if self._has_inv and self._optimizer.get_time_variant_grads():
            for t, g_cpu in all_vgrads.items():
                if g_cpu is not None:
                    self._optimizer.set_time_variant_grads(t, [g_cpu.to(self.device)])

        if self._has_inv:
            self._last_frame_results = {t: {"loss": all_losses[t]} for t in t_list}
        else:
            # No-theta ranks own their frames end to end and advance their own
            # h_t, so main steps only the frames it computed itself.  Listing the
            # others here would make main advance a hidden state it does not own
            # and, worse, need their eps shipped over every step to do it.
            self._last_frame_results = {t: {"loss": all_losses[t]}
                                        for t in t_list if t in all_frame_data}
        for t, (x_tilde_cpu, eps_cpu) in all_frame_data.items():
            if x_tilde_cpu is not None:   # None = main's own frame, already current
                param = self._optimizer.time_variant_params[t][0]
                param.copy_(x_tilde_cpu.to(param.device, non_blocking=True))
            if t in self._last_frame_results:
                self._last_frame_results[t]["eps"] = (
                    eps_cpu.to(self.device, non_blocking=True)
                    if isinstance(eps_cpu, torch.Tensor) else eps_cpu
                )

    def _await_result(self, i):
        """Worker i's result for this step, raising if it failed or died.

        A plain blocking get turns any worker crash into a hang: the run stops
        making progress with no traceback and no exit.  Polling instead lets a
        dead process be noticed and reported.

        Startup is covered separately: _setup_workers waits on each worker's
        ready Event before joining the rendezvous, and routes a worker that died
        on the way up back through here to surface its traceback.
        """
        proc, result_q = self._workers[i], self._worker_result_qs[i]
        res = None
        while res is None:
            try:
                res = result_q.get(timeout=_RESULT_POLL_S)
            except queue.Empty:
                if proc.is_alive():
                    continue                # merely slow — keep waiting
                try:                        # dead: catch a report still in flight
                    res = result_q.get(timeout=_RESULT_POLL_S)
                except queue.Empty:
                    raise RuntimeError(
                        f"multi-GPU worker (pid {proc.pid}) exited with code "
                        f"{proc.exitcode} without reporting a result"
                    ) from None
        if isinstance(res, tuple) and res and res[0] == 'error':
            raise RuntimeError(
                f"multi-GPU worker on device {res[1]} failed:\n{res[2]}"
            )
        return res

    def gather_worker_frames(self):
        """Pull the workers' per-frame parameters into main, once.

        Only the theta path needs this every step, since there the gradient has
        to cross the ranks anyway.  A method with no theta keeps each frame on
        the rank that computed it, so main asks for them when it actually wants
        the whole sequence, which is when the reconstruction is read out.
        """
        if self._workers is None or self._has_inv:
            return
        worker_frames = self._worker_meta['worker_frames']
        for i, blk in enumerate(worker_frames):
            self._worker_task_qs[i].put(('collect', list(blk)))
        for i in range(len(self._worker_result_qs)):
            _, frames = self._await_result(i)
            for t, value in frames.items():
                param = self._optimizer.time_variant_params[t][0]
                param.copy_(value.to(param.device))

    def _multi_gpu_batch(self, t_list):
        """One-step SPMD batch.

        Every rank computes its frame block; the θ-grad is all-reduced across
        ranks (main = rank 0); each rank steps.  Variant grads gather to main
        (tiny) so it keeps the full per-frame state for eval/save/output.
        """
        frame_lists   = self._worker_meta['frame_lists']
        worker_frames = self._worker_meta['worker_frames']
        windowed      = self.is_windowed_batch

        # Every rank must join the same all_reduce collective each step, so all
        # workers get a task; each computes only its share of the sampled batch
        # (empty share → zero θ-grad contribution).
        for i, blk in enumerate(worker_frames):
            blk_set = set(blk)
            share = [t for t in t_list if t in blk_set]
            halo  = self._halo_for_worker(share) if windowed else {}
            self._worker_task_qs[i].put(('step', halo, share))

        main_g_inv, all_losses, all_frame_data = \
            self._compute_local_block(frame_lists[0], t_list, windowed)

        # ---- all-reduce θ-grad across all ranks (rank 0 = main) ----
        if self._has_inv:
            if self._use_nccl:
                dist.all_reduce(main_g_inv, op=dist.ReduceOp.SUM)
            self.set_time_invariant_grad_flat(main_g_inv)

        # ---- collect workers' variant grads / losses / DDS frame_data ----
        all_vgrads = {}
        for i in range(len(self._worker_result_qs)):
            _, variant_grads, frame_losses, frame_data = self._await_result(i)
            all_losses.update(frame_losses)
            all_vgrads.update(variant_grads)
            all_frame_data.update(frame_data)

        self._fold_worker_results(t_list, all_vgrads, all_losses, all_frame_data)

        # ---- main steps (θ all-reduced + all φ); no-inv already stepped ----
        if self._has_inv:
            self._apply_invariant_regularizer()
            self._opt_vars = self._step_optimizer()

        return float(np.mean([all_losses[t] for t in t_list]))
