"""Multi GPU engine of TSDAlgorithm, which distributes the frames over the GPUs.

It follows the data parallel scheme of PyTorch's DistributedDataParallel, with
frames in place of training samples. Every GPU holds a copy of the time
invariant parameters θ and computes the gradients of its own frames. The θ
gradients are then summed with one all reduce after all frames, so θ may also
have analytic gradients. Everything attached to a frame index,
the per frame parameters φ_t, the hidden states h_t, the projectors and the
measurements, lives only on the GPU that owns that frame.

With N devices the engine spawns N - 1 worker processes. The main process is
rank 0 and computes the frames of devices[0] itself (_compute_local_shard), so
it takes part in every step instead of only coordinating.

At startup θ, φ and h are published once through shared memory and read once
by each worker, together with the measurements of the worker's own frames. In
every step each rank receives one 'step' task over a queue, the θ gradients are
summed over the ranks with an NCCL all reduce, and each worker returns its
losses and per frame gradients, so main holds the full sequence for evaluation
and checkpoints. A method without θ, like DDS, skips the all reduce, since its
per frame step is local.

When every map is framewise the frames are dealt round robin. When any map 
is windowed each GPU gets a contiguous block, so the temporal coupling stays 
local except at the two block edges, where the ranks exchange their
temporal_radius neighbors.
"""

import contextlib
import importlib
import inspect
import pickle
import queue
import traceback
import warnings
import weakref
from multiprocessing.shared_memory import SharedMemory
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as _mp

from tomosipo_dynamic.DynamicData import dynamic_data

# How long main waits for a worker's result before checking that the worker is
# still alive. A worker that is only slow keeps being waited on.
_RESULT_POLL_S = 5.0


def _read_shm(name, numel):
    """Copy a float32 block out of shared memory and close the handle.

    Main owns and unlinks the segments, workers read them once at startup.
    """
    shm = SharedMemory(name=name)
    try:
        return np.array(np.ndarray((numel,), dtype=np.float32, buffer=shm.buf))
    finally:
        shm.close()


def _unlink_shm(blocks):
    """Release the startup segments. Runs from a finalizer too, so it never raises.

    The segments are as large as θ, hundreds of MB, and a segment that is never
    released stays in /dev/shm after the process exits, so this must run even
    when the engine is never closed.
    """
    while blocks:
        shm = blocks.pop()
        try:
            shm.close()
            shm.unlink()
        except Exception:
            pass


def _mp_worker_fn(init_dict, task_q, result_q):
    """Persistent worker, one per GPU, at module level so it can be pickled under 'spawn'.

    _worker_loop boots the rank and runs the steps. This function only turns a
    crash into a reported failure instead of a hang.

    Result tuple: (device_id, variant_grads, frame_losses, frame_data), or
    ('error', device_id, traceback) when this rank raised.
    """
    try:
        _worker_loop(init_dict, task_q, result_q)
    except Exception:
        _report_worker_error(init_dict, result_q)


def _worker_loop(init_dict, task_q, result_q):
    """Boot this rank, then serve one task at a time until shutdown."""
    algo, dev, has_inv, use_nccl = _worker_boot(init_dict)
    device_id = init_dict['device_id']

    while True:
        task = task_q.get()
        if task is None:            # shutdown
            break
        kind, *args = task
        if kind == 'collect':
            result_q.put((device_id, _collect_frames(algo._optimizer, args[0])))
            continue
        if kind != 'step':
            raise ValueError(f"unknown task {kind!r}")

        # The shard may repeat a frame when sampling with replacement, and may be
        # empty. An empty shard still joins the sum of the θ gradients.
        neighbors, shard = args
        # φ_t of the frames just outside this rank's block, so the windowed
        # path can regenerate those x_t.
        for t, phi_t in neighbors.items():
            algo._optimizer.time_variant_params[t][0].copy_(phi_t.to(dev))
        frame_results, frame_losses = _compute_shard(algo, shard)

        variant_grads = {}
        if not has_inv:
            # Without θ, as in DDS, each rank steps and keeps its own frames.
            # Main collects them once, with a 'collect' task.
            algo._step_optimizer()
            algo.hidden_step(algo.current_state(), frame_results)
        else:
            variant_grads = _variant_grads(algo._optimizer, frame_results.keys())
            gflat = algo.get_time_invariant_grad_flat()
            if use_nccl:
                dist.all_reduce(gflat, op=dist.ReduceOp.SUM)
            algo.set_time_invariant_grad_flat(gflat)
            # Every rank adds R_θ to the summed gradient, so all copies of θ
            # take the same step.
            algo._apply_invariant_regularizer()
            algo._step_optimizer()        # θ and φ_t of this rank's frames
            torch.cuda.synchronize(dev)

        result_q.put((device_id, variant_grads, frame_losses, {}))


def _compute_shard(algo, shard):
    """Ψ and Γ on one rank's shard of the active set, for the workers and for
    main as rank 0. Returns the frame results and their losses."""
    algo._optimizer.zero_grad()
    if algo.is_windowed:
        frame_results = algo._run_windowed(shard, algo.current_state())
    else:
        frame_results = {t: algo.update_frame(t) for t in shard}
    torch.cuda.synchronize(algo.device)
    return frame_results, {t: algo._frame_result_loss(r) for t, r in frame_results.items()}


def _worker_boot(init_dict):
    """Rebuild the solver on one worker rank. Returns (algo, dev, has_inv, use_nccl).

    Sets init_dict['ready_evt'] once the solver is built, before joining the
    NCCL rendezvous, and _setup_workers waits on it. It must be an Event and
    not a queue message. A queue put only buffers, and its feeder thread never
    runs once this process blocks in init_process_group holding the GIL, so
    main would wait forever for a report that was already written. Event.set()
    posts synchronously on this thread.

    has_inv has the same meaning as MultiGPUEngine._has_inv in the main process.
    """
    device_id = init_dict['device_id']
    inv_numel = init_dict['inv_numel']
    var_numel = init_dict['var_numel']
    h_numel   = init_dict['h_numel']
    y_shape   = tuple(init_dict['y_shape'])
    has_inv   = (inv_numel > 0)           # False for a method without θ, like DDS

    # Startup data, copied out of shared memory.
    y_np   = _read_shm(init_dict['y_shm_name'], int(np.prod(y_shape))).reshape(y_shape)
    inv_np = _read_shm(init_dict['inv_shm_name'], inv_numel)
    var_np = _read_shm(init_dict['var_shm_name'], var_numel) if var_numel else None
    h_np   = _read_shm(init_dict['h_shm_name'], h_numel) if h_numel else None

    # Rebuild the operator and the algorithm on this GPU.
    dev = torch.device(f'cuda:{device_id}')
    torch.cuda.set_device(device_id)   # the default device of this rank, which NCCL uses
    A_cls = getattr(importlib.import_module(init_dict['A_cls_module']), init_dict['A_cls_name'])
    A_worker = A_cls(**init_dict['A_init_args'], devices=[device_id])
    # This rank holds only its own frames of y, read by their global index.
    y_block = torch.from_numpy(y_np).pin_memory()
    position = {t: i for i, t in enumerate(init_dict['y_frames'])}
    y_worker = dynamic_data(A_worker.scan_geometry, frame_fn=lambda t: y_block[position[t]])

    config_worker = SimpleNamespace(**init_dict['config_dict'])
    config_worker.device      = dev
    config_worker.gpu_num     = device_id   # read by dds_video
    config_worker.active_set_size = init_dict['active_set_size']   # the global B, not this rank's shard

    algo_cls = getattr(importlib.import_module(init_dict['algo_cls_module']),
                       init_dict['algo_cls_name'])
    # Seed as the entry points do right before building the solver, so the
    # randomness at init that the parameter sync does not cover, like the
    # latents z of TD-DIP, is identical on every rank.
    if hasattr(config_worker, 'seed'):
        torch.manual_seed(config_worker.seed)
    algo = _instantiate_algo(algo_cls, A_worker, y_worker, config_worker)

    # Start from main's θ, φ and h. Afterwards every rank advances them in step.
    algo.set_time_invariant_params_flat(torch.from_numpy(inv_np).to(dev))
    torch.cuda.synchronize(dev)
    if var_np is not None:
        algo.set_time_variant_params_flat(torch.from_numpy(var_np))
        torch.cuda.synchronize(dev)
    if h_np is not None:
        # Afterwards the worker advances h_t of its own frames through hidden_step.
        algo.set_hidden_state_flat(torch.from_numpy(h_np))
    # Every rank steps its own copy of θ, so a stateful optimizer such as Adam
    # must start from main's state too. The state is empty on a fresh run and
    # matters only after load_state.
    if init_dict['opt_state'] is not None:
        algo._optimizer.load_state_dict(init_dict['opt_state'])

    # Report the finished boot before blocking in the rendezvous. Main cannot
    # notice a dead worker while it is blocked in init_process_group itself, so
    # a failure above this line must be reported while main still listens.
    # Otherwise main stalls for the full NCCL timeout and reports that instead
    # of the real failure.
    init_dict['ready_evt'].set()

    # Join the NCCL group that sums the θ gradients, only with θ and more than
    # one device.
    use_nccl = has_inv and init_dict['world_size'] > 1
    if use_nccl:
        store = dist.TCPStore(init_dict['master_addr'], init_dict['master_port'],
                              init_dict['world_size'], is_master=False)
        dist.init_process_group('nccl', store=store, rank=init_dict['rank'],
                                world_size=init_dict['world_size'])
    return algo, dev, has_inv, use_nccl


def _instantiate_algo(algo_cls, A_worker, y_worker, config_worker):
    """Instantiate algo_cls, passing a model module when its __init__ takes one."""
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
        return algo_cls(A_worker, y_worker, model_mod, config_worker)
    return algo_cls(A_worker, y_worker, config_worker)


def _variant_grads(optimizer, frames):
    """The per frame gradients of this rank on the host, for main's full state.

    φ_t is a few motion parameters per frame for MIRT and absent for TD-DIP
    with fixed latents, so a queue transfer is cheap. An image sized φ_t, a
    dense deformation field for example, would make this path too expensive.
    """
    gvar = optimizer.get_time_variant_grads()
    if not gvar:
        return {}
    return {t: gvar[t][0].detach().cpu() if gvar[t] and gvar[t][0] is not None else None
            for t in frames}


def _collect_frames(optimizer, frames):
    """The per frame parameters of this rank, for main's one time gather.

    Without θ, φ_t stays on the rank that computed it, so this is how main
    assembles the full sequence when it needs it.
    """
    return {int(t): optimizer.time_variant_params[int(t)][0].detach().cpu().clone()
            for t in frames}


def _report_worker_error(init_dict, result_q):
    """Send this rank's traceback to main as ('error', device_id, traceback).

    Main blocks on result_q, so a worker that dies without reporting would hang
    the whole run instead of failing it.
    """
    result_q.put(('error', init_dict['device_id'], traceback.format_exc()))


class MultiGPUEngine:
    """Frame parallel execution of TSDAlgorithm over several GPUs.

    Used when no map is 'global'. TSDAlgorithm._run_active_set decides the
    dispatch. The workers are spawned on the first distributed step.
    """

    # The function each spawned worker runs.
    _worker_fn = staticmethod(_mp_worker_fn)

    # One record per spawned worker (proc, task_q, result_q, ready), None until
    # the workers are spawned.
    _workers = None

    def _distribute_frames(self, T, n_gpus):
        """Assign the frames to the GPUs. Contiguous blocks when any map couples
        neighboring frames, with the neighbors at the edges sent by
        _edge_neighbors, otherwise round robin."""
        coupled = any(scope != 'framewise' for scope in
                      (self.prior_map_temporal_scope,
                       self.data_consistency_map_temporal_scope,
                       self.hidden_step_temporal_scope))
        if not coupled:
            return [list(range(w, T, n_gpus)) for w in range(n_gpus)]

        if self.prior_map_temporal_scope != 'framewise':
            # A coupled Ψ is defined only on a whole chunk, for a pretrained
            # clip model exactly its clip length, so the split must be in whole
            # chunks, otherwise a rank would get a partial clip the model cannot
            # score. With fewer chunks than devices the extra ranks stay empty,
            # which the step allows.
            C = max(1, self.temporal_chunk_size)
            chunks = [list(range(s, min(s + C, T))) for s in range(0, T, C)]
            # Balanced and contiguous. The first len(chunks) % n_gpus ranks take
            # one chunk more than the rest. Dealing by a ceil sized stride instead
            # would give the early ranks a full share and leave the last ones
            # empty.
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

    def _setup_workers(self):
        """Spawn one worker per GPU except devices[0], which the main process runs."""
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

        self._shm_blocks = []
        inv_name = self._publish_shm(inv_np, inv_numel)
        var_name = self._publish_shm(var_np, var_numel)
        h_name   = self._publish_shm(h_np,   h_numel)
        # Unlink even if close() is never called and __del__ never fires.
        weakref.finalize(self, _unlink_shm, self._shm_blocks)

        A_kwargs    = self._A.get_init_args()
        config_dict = self._build_config_dict()
        opt_state   = self._optimizer.state_dict()

        # The frames of each rank, decided at init and recorded on the operator.
        # Main is rank 0 and works through a single device operator, built like
        # each worker's own (see _as_rank0).
        self._frame_lists = self._A.frame_lists()
        self._A_local = type(self._A)(**A_kwargs, devices=[devices[0]])
        self._has_inv = inv_numel > 0

        # NCCL rendezvous for the sum of the θ gradients, only with θ and more
        # than one device. Main is rank 0, worker w is rank w. Main's store
        # listens before any worker exists, so no worker's connection attempt
        # can take its port first.
        self._use_nccl = self._has_inv and n_gpus > 1
        master_addr    = '127.0.0.1'
        store, master_port = None, None
        if self._use_nccl:
            store = dist.TCPStore(master_addr, 0, n_gpus, is_master=True, wait_for_workers=False)
            master_port = store.port

        # Workers cover devices[1:], the main process runs the block of devices[0].
        self._workers = []
        for w in range(1, n_gpus):
            y_np = self._y_block(self._frame_lists[w])
            init_dict = {
                'device_id':       devices[w],
                'active_set_size': self.B,          # the global B, which normalizes the gradients
                'A_init_args':     A_kwargs,
                'A_cls_module':    type(self._A).__module__,
                'A_cls_name':      type(self._A).__name__,
                'y_shm_name':      self._publish_shm(y_np.ravel(), y_np.size),
                'y_shape':         y_np.shape,
                'y_frames':        list(self._frame_lists[w]),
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
            # Results come back on a Queue, so main can wait with a timeout and
            # check that the worker is alive (see _await_result). The boot
            # report is an Event, for the reason given in _worker_boot.
            task_q, result_q, ready = ctx.SimpleQueue(), ctx.Queue(), ctx.Event()
            init_dict['ready_evt'] = ready
            proc = ctx.Process(target=self._worker_fn,
                               args=(init_dict, task_q, result_q),
                               daemon=True)
            proc.start()
            self._workers.append(SimpleNamespace(proc=proc, task_q=task_q,
                                                 result_q=result_q, ready=ready))

        # Wait until every worker has booted. A worker that died on the way up
        # can be detected only before main's own init_process_group below.
        for i, worker in enumerate(self._workers):
            while not worker.ready.wait(timeout=_RESULT_POLL_S):
                if not worker.proc.is_alive():
                    self._await_result(i)   # raises with the worker's traceback
                    break

        # Main joins the group as rank 0 and blocks until every worker has joined.
        if self._use_nccl:
            torch.cuda.set_device(devices[0])
            dist.init_process_group('nccl', store=store, rank=0, world_size=n_gpus)

    def _publish_shm(self, values, numel):
        """Allocate a shared memory block for startup, fill it and return its name."""
        shm = SharedMemory(create=True, size=max(int(numel) * 4, 1))
        self._shm_blocks.append(shm)
        if values is not None and numel:
            np.ndarray((numel,), dtype=np.float32, buffer=shm.buf)[:] = values
        return shm.name

    def _y_block(self, frames):
        """The measurements of the given frames, stacked as a contiguous float32
        array for one worker's shared memory block. A streamed y is read only
        for these frames."""
        if not frames:
            return np.zeros(0, dtype=np.float32)
        return np.stack([np.asarray(torch.as_tensor(self._y[t]).cpu(), dtype=np.float32)
                         for t in frames])

    def _build_config_dict(self):
        """Copy self._config into a picklable dict for the workers."""
        config_dict = {}
        dropped = []
        for key, val in vars(self._config).items():
            try:
                pickle.dumps(val)
                config_dict[key] = val
            except Exception:
                dropped.append(key)
        if dropped:
            # Workers rebuild their config from this dict, so a field dropped
            # here exists on main but not on the workers. Harmless if nothing
            # reads it, silently different results if something does.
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

    def _distributed_step(self, t_list):
        """Run one step over all devices. Ψ and Γ run on every device's own
        frames of the active set, the θ gradients are summed over the devices,
        then the optimizer steps. Returns the mean frame loss."""
        shards = [[t for t in t_list if t in own] for own in map(set, self._frame_lists)]
        # Every worker gets a task, even with an empty shard, because every
        # device must join the sum of the θ gradients.
        for worker, shard in zip(self._workers, shards[1:]):
            neighbors = self._edge_neighbors(shard) if self.is_windowed else {}
            worker.task_q.put(('step', neighbors, shard))

        theta_grad, losses, frame_data = self._compute_local_shard(shards[0])
        if self._has_inv:
            if self._use_nccl:
                dist.all_reduce(theta_grad, op=dist.ReduceOp.SUM)
            self.set_time_invariant_grad_flat(theta_grad)

        variant_grads = {}
        for i in range(len(self._workers)):
            _, worker_grads, worker_losses, worker_data = self._await_result(i)
            variant_grads.update(worker_grads)
            losses.update(worker_losses)
            frame_data.update(worker_data)

        self._merge_worker_results(t_list, variant_grads, losses, frame_data)
        # Each worker has already stepped its own copy of θ and its own frames.
        # Without θ, as in DDS, the main process has stepped its frames too.
        if self._has_inv:
            self._apply_invariant_regularizer()
            self._opt_vars = self._step_optimizer()
        return float(np.mean([losses[t] for t in t_list]))

    def _edge_neighbors(self, frames):
        """The per frame parameters at the boundary of a contiguous block, read
        from main's state after the last step.

        Workers regenerate x_t up to temporal_radius frames beyond the block
        from these and the replicated θ. The radius is widened at init to the
        largest required_temporal_radius of the coupled regularizers, 2 for a
        second difference R_Φ for example.
        """
        # Without per frame parameters, as in TD-DIP with fixed latents, the
        # neighbors regenerate from z and the summed θ, so nothing is sent.
        if not frames or not self._optimizer.time_variant_params:
            return {}
        R = self.temporal_radius
        neighbors = (list(range(frames[0] - R, frames[0]))
                     + list(range(frames[-1] + 1, frames[-1] + 1 + R)))
        return {t: self._optimizer.time_variant_params[t][0].detach().cpu()
                for t in neighbors if 0 <= t < self.T}

    def _compute_local_shard(self, frames):
        """Rank 0's shard of the step, run in the main process on the single
        device operator of devices[0]. Main holds every φ_t, so it needs no
        neighbors sent. Returns (flat θ gradient or None, losses, frame_data).
        """
        with self._as_rank0():
            fr, losses = _compute_shard(self, frames)
            g_inv = self.get_time_invariant_grad_flat() if self._has_inv else None

            frame_data = {}
            if not self._has_inv:
                # Without θ, main steps its own frames like a worker. Only eps is
                # passed on, None marks φ_t as already current.
                self._step_optimizer()
                for t in frames:
                    r = fr.get(t)
                    frame_data[t] = (None, r.get("eps") if isinstance(r, dict) else None)
                # Unlike a worker, main skips hidden_step here. TSDAlgorithm.step
                # advances the whole sequence once, and a second call would
                # advance the DDS frame_clock twice.
        return g_inv, losses, frame_data

    @contextlib.contextmanager
    def _as_rank0(self):
        """Run a block as the rank 0 worker.

        Every worker holds a single device operator for its own GPU and does all
        its work there, including the neighbors at the edges of its block. Inside this
        block the main process does the same for devices[0]. Outside it self._A
        is the full operator again, which dispatch, routing and a rebin act on.
        """
        saved, self._A = self._A, self._A_local
        try:
            yield
        finally:
            self._A = saved

    def _await_result(self, i):
        """Worker i's result for this step. Raises if the worker failed or died.

        A plain blocking get would turn a worker crash into a hang, with no
        traceback and no exit. Polling notices a dead process and reports it.

        Startup is covered separately. _setup_workers waits on each worker's
        ready Event before joining the rendezvous, and sends a worker that died
        on the way up through here to show its traceback.
        """
        proc, result_q = self._workers[i].proc, self._workers[i].result_q
        res = None
        while res is None:
            try:
                res = result_q.get(timeout=_RESULT_POLL_S)
            except queue.Empty:
                if proc.is_alive():
                    continue                # only slow, keep waiting
                try:                        # dead, catch a report still in flight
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

    def _merge_worker_results(self, t_list, all_vgrads, all_losses, all_frame_data):
        """Fold the workers' results into main's state, so main holds the full
        per frame sequence for evaluation, checkpoints and output."""
        # Per frame gradients of the workers' frames, main's own are already set.
        # Ranks without θ stepped φ_t themselves, so there is nothing to fold.
        if self._has_inv and self._optimizer.get_time_variant_grads():
            for t, g_cpu in all_vgrads.items():
                if g_cpu is not None:
                    self._optimizer.set_time_variant_grads(t, [g_cpu.to(self.device)])

        if self._has_inv:
            self._last_frame_results = {t: {"loss": all_losses[t]} for t in t_list}
        else:
            # Ranks without θ own their frames and advance their own h_t, so
            # main steps only the frames it computed itself. Listing the others
            # would make main advance a hidden state it does not own and need
            # their eps sent every step.
            self._last_frame_results = {t: {"loss": all_losses[t]}
                                        for t in t_list if t in all_frame_data}
        for t, (x_tilde_cpu, eps_cpu) in all_frame_data.items():
            if x_tilde_cpu is not None:   # None for main's own frames, already current
                param = self._optimizer.time_variant_params[t][0]
                param.copy_(x_tilde_cpu.to(param.device, non_blocking=True))
            if t in self._last_frame_results:
                self._last_frame_results[t]["eps"] = (
                    eps_cpu.to(self.device, non_blocking=True)
                    if isinstance(eps_cpu, torch.Tensor) else eps_cpu
                )

    def gather_worker_frames(self):
        """Pull the workers' per frame parameters into main, once.

        With θ this happens every step, since the gradients cross the ranks
        anyway. A method without θ keeps each frame on the rank that computed
        it, so main asks for them when it needs the whole sequence, which is
        when the reconstruction is read out.
        """
        if self._workers is None or self._has_inv:
            return
        for worker, frames in zip(self._workers, self._frame_lists[1:]):
            worker.task_q.put(('collect', list(frames)))
        for i in range(len(self._workers)):
            _, frames = self._await_result(i)
            for t, value in frames.items():
                param = self._optimizer.time_variant_params[t][0]
                param.copy_(value.to(param.device))

    def close(self):
        """Shut the workers down and release their shared memory.

        Call close() when done with a multi GPU solver, and before building
        another one in the same process. Safe to call more than once, and does
        nothing on a single GPU.
        """
        self._teardown_workers()

    def _teardown_workers(self):
        """Best effort shutdown. Runs from __del__, so nothing here may raise."""
        if self._workers is None:
            _unlink_shm(getattr(self, '_shm_blocks', []))
            return
        for worker in self._workers:
            try:
                worker.task_q.put(None)
            except Exception:
                pass
        for worker in self._workers:
            worker.proc.join(timeout=10)
            if worker.proc.is_alive():
                worker.proc.terminate()
        if getattr(self, '_use_nccl', False) and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass
        _unlink_shm(getattr(self, '_shm_blocks', []))
        self._workers = None

    def __del__(self):
        try:
            self._teardown_workers()
        except Exception:
            pass
