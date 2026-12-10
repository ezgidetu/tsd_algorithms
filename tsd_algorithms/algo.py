import os

import numpy as np
import torch

from tomosipo_dynamic.DynamicData import dynamic_data, is_dynamic_data
from tsd_algorithms.parallel import MultiGPUEngine
from tsd_algorithms.optim import TSDOptimizer, AdamOptimizer, StepContext

# TSDAlgorithm holds the three maps, Ψ (prior_map), Γ (data_consistency_map,
# split into upstream_grads and downstream_grads) and H (hidden_step), and the
# drivers that run them. The multi GPU engine lives in parallel.py.

# Temporal scopes are ordered: a map with 'global' scope is "more coupled"
# than a 'windowed' one, which is more coupled than 'framewise'.
TEMPORAL_SCOPE = {'framewise': 0, 'windowed': 1, 'global': 2}

def _widest_temporal_scope(*scopes):
    return max(scopes, key=lambda scope: TEMPORAL_SCOPE[scope])

def _coupled_regularizers(regularizers):
    """The regularizers that reach beyond their own frame."""
    return [p for p in regularizers
            if p is not None and getattr(p, 'temporal_scope', 'framewise') != 'framewise']

def interpolate_frames(values, old_centers, new_centers):
    """Used by rebin. Resample per-frame values from the old frame center times to 
    the new ones. Each new frame is a linear blend of the two old frames around it, 
    and new frames beyond either end continue the line of the end segment.
    """
    if len(values) == 1:
        # Nothing to blend. Each new frame gets its own copy, so the optimizer
        # never updates one tensor shared by several frames.
        return [values[0] * 1 for _ in new_centers]
    last = len(old_centers) - 2
    resampled = []
    for c in new_centers:
        a = min(max(np.searchsorted(old_centers, c) - 1, 0), last)   # left end of c's segment
        w = (c - old_centers[a]) / (old_centers[a + 1] - old_centers[a])
        resampled.append(values[a] + float(w) * (values[a + 1] - values[a]))
    return resampled

class TSDAlgorithm(MultiGPUEngine):

    # Which frames does each map need? (its temporal scope, the map's reach)
    #   'framewise'   only frame t. Any active set, frames dealt round robin.
    #   'windowed'    a bounded window. The active set is evaluated in blocks of
    #                 temporal_chunk_size frames plus temporal_radius neighbors
    #                 on either side, and each device gets one contiguous run.
    #                 Two typical uses. Temporal TV reads one neighbor on each
    #                 side, so the radius is 1 and any block size works. A video
    #                 prior trained on clips of fixed length takes one clip per
    #                 block and needs no neighbors, so the radius is 0.
    #   'global'      the whole sequence. Every frame in every iteration, all
    #                 collected on one device.
    # Subclasses override these, a temporal regularizer raises the Γ scope at init.
    prior_map_temporal_scope            = 'framewise'
    data_consistency_map_temporal_scope = 'framewise'
    hidden_step_temporal_scope          = 'framewise'

    # Does the downstream half of Γ backpropagate through Ψ? Then one backward
    # pass spans every frame Ψ couples, and Γ takes the scope of Ψ. True for
    # SAMCIRT, TD-DIP and DPS, False for DDS, which updates the clean frame
    # directly. It matters only when Ψ is coupled, and True is the safe default.
    downstream_differentiates_prior_map = True

    # The windowed path processes the active set in blocks of temporal_chunk_size
    # frames, each with temporal_radius neighboring frames on either side. Both
    # can be overridden in config.
    temporal_radius     = 1
    temporal_chunk_size = 2

    # Where the time variant parameters live. 'device' places frame t's on
    # device_for(t), so a step never crosses the host bus. 'host' keeps them on
    # the host and streams them every step, for sequences that do not fit on
    # the devices, at the cost of multi GPU scaling.
    frame_state_residency = 'device'

    # Names of the method's own attributes that save_state stores and load_state restores. 
    # e.g., dds_video lists 'frame_clock', each frame's position in its schedule.
    checkpoint_attributes = ()

    def __init__(self, A, y, *, image_space_regularizer=None, variant_regularizer=None,
                 invariant_regularizer=None, optimizer, config=None):
        self._A = A
        self._y = y
        self.T = A.num_bins
        self._config = config
        self.device = getattr(config, "device",
                              torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        # Active set size B, the number of frames that contribute to one iteration.
        self.B = getattr(config, "active_set_size", A.num_bins)

        if is_dynamic_data(y):
            # Frames are read on demand, so the host holds only the active ones.
            self.backend = "torch" if isinstance(y[0], torch.Tensor) else "numpy"
        elif isinstance(y, torch.Tensor):
            self.backend = "torch"
            if y.device.type == "cpu" and not y.is_pinned():
                self._y = y.pin_memory()
        elif isinstance(y, np.ndarray):
            self.backend = "numpy"
        else:
            raise TypeError(f"Unsupported data type for y: {type(y)!r}. "
                            "Expected torch.Tensor, np.ndarray or DynamicData.")
        self.is_torch = self.backend == "torch"
        self.no_grad_ctx = torch.no_grad()

        # A plain torch optimizer is wrapped, so the rest always sees a TSDOptimizer.
        if isinstance(optimizer, torch.optim.Optimizer) and not isinstance(optimizer, TSDOptimizer):
            optimizer = AdamOptimizer.from_optimizer(optimizer)
        self._optimizer = optimizer
        self._opt_vars = {}
        self.is_theta_trainable = len(optimizer.time_invariant_params) > 0
        self.loss_history = []

        # R_X may be one term or a list of terms, each with its own temporal_scope.
        if image_space_regularizer is None:
            image_space_regularizer = []
        elif not isinstance(image_space_regularizer, (list, tuple)):
            image_space_regularizer = [image_space_regularizer]
        self.image_space_regularizers = list(image_space_regularizer)
        self.variant_regularizer = variant_regularizer
        self.invariant_regularizer = invariant_regularizer

        # Attached regularizers widen the scope of Γ. An image space term such
        # as temporal TV reads neighboring x_t and widens the upstream half.
        # A neighbor coupled R_Phi reads neighboring phi_t and widens the
        # downstream half, which also takes the scope of Ψ when it
        # backpropagates through Ψ. 
        image_terms = _coupled_regularizers(self.image_space_regularizers)
        param_terms = _coupled_regularizers([variant_regularizer])
        declared = self.data_consistency_map_temporal_scope
        self.upstream_temporal_scope = _widest_temporal_scope(
            declared, *(p.temporal_scope for p in image_terms))
        self.downstream_temporal_scope = _widest_temporal_scope(
            declared, *(p.temporal_scope for p in param_terms),
            self.prior_map_temporal_scope if self.downstream_differentiates_prior_map else declared)
        self.data_consistency_map_temporal_scope = _widest_temporal_scope(
            self.upstream_temporal_scope, self.downstream_temporal_scope)

        self._x_cache = {}  # neighboring frames for a coupled Γ, empty otherwise

        self.temporal_radius = getattr(config, 'temporal_radius', self.temporal_radius)
        for p in image_terms + param_terms:
            self.temporal_radius = max(self.temporal_radius, getattr(p, 'required_temporal_radius', 1))
        self.temporal_chunk_size = getattr(config, 'temporal_chunk_size', self.temporal_chunk_size)

        # Spread the frames over the devices only if every map can be split.
        # A global map cannot, and a windowed Ψ needs at least two chunks.
        is_multi_gpu = self.is_torch and len(A.devices) > 1
        is_prior_map_splittable = (
            self.prior_map_temporal_scope == 'framewise'
            or (self.prior_map_temporal_scope == 'windowed' and self.T > self.temporal_chunk_size))
        is_data_consistency_map_splittable = self.data_consistency_map_temporal_scope != 'global'
        is_hidden_step_splittable = self.hidden_step_temporal_scope == 'framewise'
        self._is_spread_over_devices = (is_multi_gpu and is_prior_map_splittable
                                        and is_data_consistency_map_splittable
                                        and is_hidden_step_splittable)

        self._assign_frames_to_devices()

        # The frames of the current partition (all of them unless run() splits
        # the sequence, see _partitions), the queue of a shuffled or ordered
        # sweep, and the frames processed so far (see epoch).
        self._partition = list(range(self.T))
        self._sweep_queue = []
        self._frames_processed = 0
        # Where run() currently is determined by the index of current partition 
        # and the number of steps done in it. A checkpoint stores both, so a resumed run()
        # skips the partitions and steps that are already done.
        self._partition_idx = 0
        self._partition_step = 0
        # The arguments of every rebin call on this solver.
        # Used by load_state.
        self._rebins = []

    def current_state(self):
        """Return the mutable solver state used by the hidden step."""
        return self

    def prior_map(self, t, state=None, requires_grad=False):
        """Evaluate the prior map Ψ, which gives each frame x_t and the auxiliary
        data aux_t that Γ needs (e.g. Tweedie eps or motion Jacobians).

        A framewise Ψ is called with one frame index t and returns (x_t, aux_t).
        A windowed or global Ψ is called with a list of frame indices, [t] for a
        single frame, and returns {t: (x_t, aux_t)}. The default is the identity
        x_t = φ_t, plain reconstruction without a generative prior.
        """
        del state, requires_grad
        return self._optimizer.time_variant_params[t][0], None

    def data_consistency_map(self, t, x_t, aux_t=None, state=None):
        """Apply the data consistency map Γ.

        A framewise or windowed Γ is called per frame with (t, x_t, aux_t, state)
        and returns {"loss": ...}. A global Γ is called once with
        (t_list, {t: x_t}, {t: aux_t}, state) and returns {t: result}. The
        default routes upstream_grads through downstream_grads into the
        optimizer, which steps once all frames of the step are done.
        """
        del aux_t, state
        residual_t, grad_x_t = self.upstream_grads(x_t, t)
        self.downstream_grads(x_t, grad_x_t, t)
        return {"loss": self.data_loss(residual_t)}

    def hidden_step(self, state, frame_results):
        """Advance the hidden state h_t. A no-op by default, diffusion methods
        override it with their DDIM or DDPM step on frame_results."""
        del frame_results
        return state

    def set_eval_mode(self):
        pass

    def get_time_invariant_params_flat(self) -> torch.Tensor:
        """All time-invariant parameters as a single flat GPU tensor."""
        parts = [p.data.flatten() for p in self._optimizer.time_invariant_params]
        return torch.cat(parts) if parts else torch.zeros(0)

    def set_time_invariant_params_flat(self, flat: torch.Tensor):
        """Load a flat tensor into time-invariant parameters (worker init)."""
        offset = 0
        for p in self._optimizer.time_invariant_params:
            n = p.numel()
            p.data.copy_(flat[offset:offset + n].view_as(p))
            offset += n

    def get_time_invariant_grad_flat(self) -> torch.Tensor:
        """Collect time-invariant gradients as a single flat GPU tensor."""
        return torch.cat([(g if g is not None else torch.zeros_like(p.data)).flatten()
                          for g, p in zip(self._optimizer.get_time_invariant_grads(),
                                          self._optimizer.time_invariant_params)])

    def set_time_invariant_grad_flat(self, flat: torch.Tensor):
        """Install all-reduced gradient into the optimizer before step()."""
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

    # Methods with a hidden state h_t (e.g. the noisy diffusion states of DDS)
    # override these two, so that workers receive the initial h_t once at
    # startup. Each worker then advances its own frames' h_t with hidden_step,
    # with no exchange per step. Methods without one (SAMCIRT, TD-DIP) keep the
    # defaults.

    def get_hidden_state_flat(self):
        """All per-frame hidden state as a flat CPU tensor, or None if stateless."""
        return None

    def set_hidden_state_flat(self, flat):
        """Load a flat CPU tensor into the per-frame hidden state (worker init)."""
        pass

    def update_frame(self, t):
        state = self.current_state()
        x_t, aux_t = self._prior_map_for_frame(t, requires_grad=True, state=state)
        frame_result = self.data_consistency_map(t, x_t, aux_t, state)
        if self.data_consistency_map_temporal_scope != 'framewise':
            self._x_cache[t] = x_t.detach() if isinstance(x_t, torch.Tensor) else x_t
        return frame_result

    def _assign_frames_to_devices(self):
        """Decide which device each frame runs on, record it on the operator,
        and move each frame's time variant parameters there.
        """
        n = len(self._A.devices)
        if self._is_spread_over_devices:
            frame_lists = self._split_frames(self.T, n)
        else:
            frame_lists = [list(range(self.T))] + [[] for _ in range(n - 1)]
        self._A.assign_frames(frame_lists)

        if not self.is_torch or self.frame_state_residency != 'device':
            return
        # When spread, the main process keeps all frames on its own device.
        # Views are not moved, so the method and the optimizer share one tensor.
        home = self._A.frame_lists()[0][0] if self._is_spread_over_devices else None
        for t, p_list in enumerate(self._optimizer.time_variant_params):
            if t >= self.T:
                break
            target = self.device_for(t if home is None else home)
            for i, p in enumerate(p_list):
                if (not isinstance(p, torch.Tensor) or str(p.device) == target
                        or p._base is not None):
                    continue
                p_list[i] = p.detach().to(target).requires_grad_(p.requires_grad)

    @property
    def is_windowed_batch(self):
        """Does a step take the chunked windowed path? Read by the single device
        path and by every multi GPU rank, so they always agree."""
        return 'windowed' in (self.prior_map_temporal_scope,
                              self.data_consistency_map_temporal_scope)

    def device_for(self, t):
        """The device frame t runs on, as recorded on the operator."""
        return self._A.device_for(t)

    def step_context(self):
        """What the optimizer is lent for one step(), see optim.StepContext.

        Rebuilt per step rather than stored, so an operator swapped mid-run
        (rebin) is picked up without the optimizer holding a stale reference.
        """
        return StepContext(operator=self._A, device_for=self.device_for)

    def _step_optimizer(self):
        """Apply the optimizer's update, Γ's second half.

        Both batch paths and both worker paths go through here, so a subclass
        can change or time the update by overriding this one method.
        """
        return self._optimizer.step(self.step_context())

    def _move_to_frame_device(self, value, target):
        if isinstance(value, torch.Tensor):
            return value if str(value.device) == target else value.to(target)
        if isinstance(value, tuple):
            return tuple(self._move_to_frame_device(v, target) for v in value)
        if isinstance(value, list):
            return [self._move_to_frame_device(v, target) for v in value]
        if isinstance(value, dict):
            return {k: self._move_to_frame_device(v, target) for k, v in value.items()}
        return value

    def _on_frame_devices(self, proxies):
        """Move each x_t of a coupled Ψ to its own frame's device, where its y_t
        is. aux_t stays where Ψ made it, for the method's own hidden_step."""
        return {t: (self._move_to_frame_device(x_t, self.device_for(t)), aux_t)
                for t, (x_t, aux_t) in proxies.items()}

    def _prior_map_for_frame(self, t, requires_grad=False, state=None):
        state = self.current_state() if state is None else state
        if self.prior_map_temporal_scope != 'framewise':
            # Single-frame reads (evaluate / get_x_dyn) go through the set
            # convention: a coupled Ψ always receives a list of frames.
            result = self.prior_map([t], state=state, requires_grad=requires_grad)[t]
        else:
            result = self.prior_map(t, state=state, requires_grad=requires_grad)
        x_t, aux_t = result if (isinstance(result, tuple) and len(result) == 2) else (result, None)
        target = self.device_for(t)
        return (
            self._move_to_frame_device(x_t, target),
            self._move_to_frame_device(aux_t, target),
        )

    def _frame_result_loss(self, frame_result):
        if isinstance(frame_result, dict):
            frame_result = frame_result.get("loss", 0.0)
        if isinstance(frame_result, torch.Tensor):
            return float(frame_result.detach().cpu().item())
        if isinstance(frame_result, np.ndarray):
            return float(frame_result.item())
        if frame_result is None:
            return 0.0
        return float(frame_result)

    def _apply_invariant_regularizer(self):
        """Add R_theta gradient into the optimizer before step()."""
        if self.invariant_regularizer is not None:
            p_inv = self._optimizer.time_invariant_params
            if p_inv:
                g_theta = self.invariant_regularizer.grad_theta(p_inv[0], self)
                self._optimizer.accumulate_grad(0, grads_invariant=[g_theta],
                                                grads_variant=[])

    def _single_gpu_batch(self, t_list):
        state = self.current_state()

        if 'global' in (self.prior_map_temporal_scope,
                        self.data_consistency_map_temporal_scope):
            # All frames of the active set are generated before Γ runs.
            if self.prior_map_temporal_scope != 'global':
                proxies = {t: self._prior_map_for_frame(t, requires_grad=True, state=state)
                           for t in t_list}
            else:
                proxies = self._on_frame_devices(
                    self.prior_map(t_list, state=state, requires_grad=True))

            if self.data_consistency_map_temporal_scope != 'framewise':
                for t, (x_t, _) in proxies.items():
                    self._x_cache[t] = x_t.detach() if isinstance(x_t, torch.Tensor) else x_t

            if self.data_consistency_map_temporal_scope != 'global':
                frame_results = {t: self.data_consistency_map(t, x_t, aux_t, state)
                                 for t, (x_t, aux_t) in proxies.items()}
            else:
                xs   = {t: x for t, (x, _) in proxies.items()}
                auxs = {t: a for t, (_, a) in proxies.items()}
                frame_results = self.data_consistency_map(t_list, xs, auxs, state)

        elif self.is_windowed_batch:
            frame_results = self._windowed_batch(t_list, state)
        else:
            frame_results = {t: self.update_frame(t) for t in t_list}

        self._last_frame_results = frame_results
        self._apply_invariant_regularizer()
        self._opt_vars = self._step_optimizer()

        losses = [self._frame_result_loss(r) for r in frame_results.values()]
        return sum(losses) / max(1, len(losses))

    def _windowed_batch(self, t_list, state):
        """The windowed path. The active set is split into contiguous chunks of
        temporal_chunk_size frames. Each chunk generates its frames and
        temporal_radius neighbors on either side into _x_cache, which is cleared
        before the next chunk, so only one chunk and its halo stay in memory.
        Every chunk reads the state from before the step, and the optimizer
        steps once afterwards in _single_gpu_batch.
        """
        R = self.temporal_radius
        C = max(1, self.temporal_chunk_size)
        order = sorted(t_list)
        frame_results = {}
        for i in range(0, len(order), C):
            chunk = order[i:i + C]
            lo, hi = chunk[0], chunk[-1]
            halo = [t for t in range(lo - R, hi + R + 1) if 0 <= t < self.T]
            if self.prior_map_temporal_scope != 'framewise':
                # A coupled Ψ, such as a clip model, generates the chunk and its
                # halo in one call.
                proxies = self._on_frame_devices(
                    self.prior_map(halo, state=state, requires_grad=True))
            else:
                proxies = {t: self._prior_map_for_frame(t, requires_grad=True, state=state)
                           for t in halo}
            for t, (x_t, _) in proxies.items():
                self._x_cache[t] = x_t.detach() if isinstance(x_t, torch.Tensor) else x_t
            for t in chunk:
                x_t, aux_t = proxies[t]
                frame_results[t] = self.data_consistency_map(t, x_t, aux_t, state)
            proxies.clear()
            self._x_cache.clear()
        return frame_results

    def update_batch(self, t_indices):
        """Run the frames of one step, spread over the devices when
        _is_spread_over_devices is set, otherwise on the main device."""
        t_list = [int(t) for t in (t_indices.tolist() if isinstance(t_indices, torch.Tensor) else t_indices)]

        if self._is_spread_over_devices:
            if self._workers is None:
                self._setup_workers()
            return self._multi_gpu_batch(t_list)

        return self._single_gpu_batch(t_list)

    def downstream_grads(self, x_t, grad_x_t, t):
        grads_variant = [grad_x_t]
        if self.variant_regularizer is not None and isinstance(self._optimizer, TSDOptimizer):
            p_t = self._optimizer.time_variant_params[t]
            if p_t:
                g_phi = self.variant_regularizer.grad_phi_t(p_t[0], t, self)
                grads_variant = [grad_x_t + g_phi]
        self._optimizer.accumulate_grad(t, grads_invariant=[], grads_variant=grads_variant)

    def grad_scale(self, M_t):
        """Factor on the data term gradient. The default 2/B keeps the data term a
        sum over each frame's M_t measurements, which the configs are tuned for.
        config.normalize_by_measurements also divides by M_t, so a frame weighs
        the same however many measurements it has, e.g. after a rebin, and the
        learning rates must grow by M_t. Regularizer gradients never carry it.
        """
        if getattr(self._config, 'normalize_by_measurements', False):
            return 2.0 / (self.B * M_t)
        return 2.0 / self.B

    def upstream_grads(self, x_t, t, scale=None):
        A_t = self._A[t]
        dev = self.device_for(t) if self.is_torch else None
        y_t = self._y[t].to(dev, non_blocking=True) if self.is_torch else self._y[t]
        M_t = y_t.numel() if self.is_torch else y_t.size
        scale = self.grad_scale(M_t) if scale is None else scale
        with self.no_grad_ctx:
            residual = A_t(x_t) - y_t
            grad_x_t = A_t.T(residual)
            grad_x_t *= scale
            for regularizer in self.image_space_regularizers:
                g_reg = regularizer.grad_x_t(x_t=x_t, t=t, algo=self)
                if isinstance(g_reg, torch.Tensor) or g_reg != 0.0:
                    grad_x_t.add_(g_reg)
        return residual, grad_x_t

    def data_loss(self, residual_t):
        if self.is_torch:
            return float(torch.mean(residual_t * residual_t).detach().item())
        return float(np.mean(residual_t * residual_t, dtype=np.float64))

    def total_loss(self, residual_t, x_t, t):
        loss = self.data_loss(residual_t)
        for regularizer in self.image_space_regularizers:
            loss += float(regularizer.loss_x_t(x_t=x_t, t=t, algo=self))
        return loss

    def get_opt_vars(self):
        return self._opt_vars

    def get_x_dyn(self):
        # Frames a worker owns stay on that worker until collected here.
        self.gather_worker_frames()
        return dynamic_data(
            geometry=self._A.time_stacked_volume_geometry,
            frame_fn=lambda t: self._prior_map_for_frame(t, requires_grad=False)[0],
        )

    def _partitions(self):
        """Split the sequence into contiguous partitions of config.partition_size
        frames, solved one after the other with nothing exchanged between them,
        e.g. when a video diffusion prior cannot take all T frames at once. Only
        for methods without a trainable shared θ, which the partitions would
        pull apart.
        """
        n = getattr(self._config, 'partition_size', None)
        if n is None or int(n) >= self.T:
            return [list(range(self.T))]
        if self.is_theta_trainable:
            raise RuntimeError(
                "partition_size needs all shared parameters frozen: "
                "independent partitions would diverge a trainable θ. Use it with "
                "frozen-θ methods only (e.g. diffusion priors)."
            )
        n = int(n)
        return [list(range(s, min(s + n, self.T))) for s in range(0, self.T, n)]

    def _begin_partition(self, frames):
        """Reset per trajectory state before a partition is solved. A no-op by
        default, diffusion methods rewind their reverse trajectory here."""
        del frames

    def run(self, num_steps):
        # Saves to config.checkpoint_path every config.checkpoint_every steps,
        # and after load_state skips what the saved run already did.
        path  = getattr(self._config, 'checkpoint_path', None)
        every = getattr(self._config, 'checkpoint_every', None)
        for c, frames in enumerate(self._partitions()):
            if c < self._partition_idx:
                continue
            self._partition = frames
            if self._partition_step == 0:
                self._sweep_queue = []
                self._begin_partition(frames)
            for step_num in range(self._partition_step, num_steps):
                self.step(step_num)
                self._partition_step = step_num + 1
                if path is not None and every and self._partition_step % every == 0:
                    self.save_state(path)
            self._partition_idx, self._partition_step = c + 1, 0
        # Finished, so a later run() on this instance starts over.
        self._partition_idx = 0
        return self.get_x_dyn(), self.get_opt_vars()

    def _check_checkpointable(self):
        if not self.is_torch:
            raise NotImplementedError("save_state/load_state support the torch backend only.")
        if self._is_spread_over_devices and not self.is_theta_trainable:
            # With no shared parameter each rank keeps its own frames and
            # advances their hidden state itself, so main never holds the
            # whole state and a worker would restart its trajectory.
            raise NotImplementedError(
                "save_state/load_state are not supported for a multi-GPU run of "
                "a method without shared parameters (e.g. DDS), run it on one device."
            )

    def save_state(self, path):
        """Write everything a resumed run needs to path, so that on one device it
        continues bit for bit. The file is written under a temporary name and
        renamed, so a run killed while writing keeps the previous checkpoint.
        """
        self._check_checkpointable()
        state = {
            'theta':        self.get_time_invariant_params_flat().cpu(),
            'phi':          self.get_time_variant_params_flat(),
            'h':            self.get_hidden_state_flat(),
            'optimizer':    self._optimizer.state_dict(),
            'attrs':        {k: getattr(self, k) for k in self.checkpoint_attributes},
            'frames_processed': self._frames_processed,
            'sweep_queue':  list(self._sweep_queue),
            'loss_history': list(self.loss_history),
            'partition_idx':  self._partition_idx,
            'partition_step': self._partition_step,
            'rebins':       list(self._rebins),
            'rng_torch':    torch.get_rng_state(),
            'rng_cuda':     (torch.cuda.get_rng_state(self.device)
                             if torch.device(self.device).type == 'cuda' else None),
            'rng_numpy':    np.random.get_state(),
        }
        tmp = f"{path}.tmp"
        torch.save(state, tmp)
        os.replace(tmp, path)

    def load_state(self, path):
        """Restore a checkpoint written by save_state, on a solver built the same
        way (same operator, config and seed) and before its first step. Multi
        GPU workers spawn on that step and receive the restored state.
        """
        self._check_checkpointable()
        if self._workers is not None:
            raise RuntimeError(
                "load_state must be called before the first multi-GPU step, "
                "the workers already hold their own copy of the state."
            )
        state = torch.load(path, map_location='cpu', weights_only=False)
        # Rebin first, so that phi and h fit the frames.
        for args, kwargs in state['rebins']:
            self.rebin(*args, **kwargs)
        self.set_time_invariant_params_flat(state['theta'])
        if state['phi'] is not None:
            self.set_time_variant_params_flat(state['phi'])
        if state['h'] is not None:
            self.set_hidden_state_flat(state['h'])
        if state['optimizer'] is not None:
            self._optimizer.load_state_dict(state['optimizer'])
        for k, v in state['attrs'].items():
            setattr(self, k, v)
        self._frames_processed = state['frames_processed']
        self._sweep_queue  = state['sweep_queue']
        self.loss_history  = state['loss_history']
        self._partition_idx  = state['partition_idx']
        self._partition_step = state['partition_step']
        torch.set_rng_state(state['rng_torch'])
        if state['rng_cuda'] is not None:
            torch.cuda.set_rng_state(state['rng_cuda'], self.device)
        np.random.set_state(state['rng_numpy'])

    def rebin(self, *args, **kwargs):
        """Change the temporal binning of a live solver, with the arguments of
        ScanGeometry.rebin.

        The measurements follow on their own, for contiguous and interleaved
        bins alike, since y is the scan's raw view stream.  Every per-frame
        parameter in the optimizer's slots is interpolated linearly at the new
        frame center times and extrapolated linearly beyond the two end frames,
        so this applies to methods that keep all their per-frame state there.
        The frame schedule and device assignment are rebuilt, and multi-GPU
        workers are dropped so the next step re-spawns them at the new count.
        """
        sg = self._A.scan_geometry
        if not (is_dynamic_data(self._y) and self._y.follows_binning
                and self._y.geometry is sg):
            raise ValueError(
                "rebin needs y as the raw view stream over the operator's own scan "
                "geometry, dynamic_data(A.scan_geometry, views) with views of shape "
                "(rows, projections, cols), so the measurements follow the new bins.")
        scopes = (self.prior_map_temporal_scope,
                  self.data_consistency_map_temporal_scope,
                  self.hidden_step_temporal_scope)
        if any(s != 'framewise' for s in scopes):
            raise NotImplementedError(
                "mid-run rebin is implemented for framewise scopes only; a "
                "windowed or global map reshuffles frame ownership when T changes."
            )
        if type(self).hidden_step is not TSDAlgorithm.hidden_step:
            raise NotImplementedError("a hidden state cannot be resampled in time")
        tvp = self._optimizer.time_variant_params
        if len(tvp) != self.T or not all(tvp):
            raise NotImplementedError(
                "rebin resamples the optimizer's per-frame slots, and this method "
                "keeps its per-frame state elsewhere")
        if self._optimizer.state_dict() is not None:
            raise NotImplementedError(
                "the optimizer keeps per-frame state, which cannot be resampled in time")

        old_T, old_c = self.T, sg.frame_centers
        self._A.rebin(*args, **kwargs)
        new_T, new_c = self._A.num_bins, sg.frame_centers
        slots = [[p[k].detach().to(self.device) if isinstance(p[k], torch.Tensor)
                  else np.asarray(p[k]) for p in tvp] for k in range(len(tvp[0]))]
        slots = [interpolate_frames(s, old_c, new_c) for s in slots]
        self._optimizer.time_variant_params = [[s[t] for s in slots] for t in range(new_T)]
        self._optimizer.time_variant_grads  = [None] * new_T
        self._optimizer.T = new_T

        self.T = new_T
        self.B = new_T if self.B == old_T else min(self.B, new_T)
        self._frames_processed = round(self._frames_processed * new_T / old_T)   # keeps epoch

        self._x_cache = {}
        self._partition = list(range(new_T))
        self._sweep_queue = []

        self._assign_frames_to_devices()
        self._teardown_workers()
        self._rebins.append((args, kwargs))

    def _as_index_array(self, frames):
        return (torch.tensor(frames, dtype=torch.long, device=self.device)
                if self.is_torch else np.asarray(frames, dtype=np.int64))

    def _select_indices(self):
        # The active set among the frames in play. A global map takes them all,
        # a windowed one an ordered sweep. Otherwise config.frame_sampling picks
        # 'random', B frames drawn with replacement, or 'shuffled' or 'ordered',
        # a sweep over all frames taken B at a time.
        frames = self._partition
        scopes = (self.prior_map_temporal_scope,
                  self.data_consistency_map_temporal_scope,
                  self.hidden_step_temporal_scope)
        if 'global' in scopes:
            return self._as_index_array(frames)

        mode = ('ordered' if 'windowed' in scopes
                else getattr(self._config, 'frame_sampling', 'random'))

        if mode == 'random':
            n_dev = len(self._A.devices)
            if n_dev > 1:
                # B/n_dev draws within each device's round robin block, so every
                # rank gets an equal share. The B % n_dev leftover draws go to
                # randomly chosen ranks.
                rem = self.B % n_dev
                extra = set((torch.randperm(n_dev)[:rem] if self.is_torch
                             else np.random.permutation(n_dev)[:rem]).tolist())
                picks = []
                for w in range(n_dev):
                    blk = [t for t in frames if t % n_dev == w]
                    b = self.B // n_dev + (1 if w in extra else 0)
                    if blk and b:
                        idx = (torch.randint(0, len(blk), (b,)).tolist() if self.is_torch
                               else np.random.randint(0, len(blk), size=b).tolist())
                        picks.extend(blk[i] for i in idx)
                return self._as_index_array(picks)
            idx = (torch.randint(0, len(frames), (self.B,), device=self.device) if self.is_torch
                   else np.random.randint(0, len(frames), size=(self.B,)))
            return self._as_index_array(frames)[idx]

        # A sweep drains the queue B frames at a time, then the queue is refilled.
        if not self._sweep_queue:
            order = list(frames)
            if mode == 'shuffled':
                perm = (torch.randperm(len(order)).tolist() if self.is_torch
                        else np.random.permutation(len(order)).tolist())
                order = [order[i] for i in perm]
            self._sweep_queue = order
        active_set = self._sweep_queue[:self.B]
        self._sweep_queue = self._sweep_queue[self.B:]
        return self._as_index_array(active_set)

    @property
    def epoch(self):
        """Passes over the sequence so far, the number of frames processed
        divided by T. Each step adds (frames in the active set) / T, whatever
        the sampling mode, so the value can be fractional. With T = 16 and
        B = 4, for example, it is 0.25 after one step and 1.0 after four. A
        rebin keeps it, up to rounding to a whole frame of the new binning.
        """
        return self._frames_processed / self.T

    def step(self, step_num):
        t_idx = self._select_indices()
        self._optimizer.zero_grad()
        avg_loss = float(self.update_batch(t_idx))   # Ψ, Γ and the optimizer step
        self.hidden_step(self.current_state(), self._last_frame_results)
        self._frames_processed += len(t_idx)
        self.loss_history.append(avg_loss)
        self.log_status(step_num, avg_loss)
        return avg_loss, t_idx

    def evaluate(self, x_gt=None, metric_fn=None):
        self.set_eval_mode()
        if metric_fn is None:
            from tsd_algorithms.metrics import dynamic_metrics as metric_fn

        with self.no_grad_ctx:
            if is_dynamic_data(x_gt):
                def frame_fn(t):
                    xt, _ = self._prior_map_for_frame(t, requires_grad=False)
                    return xt.detach().cpu().numpy() if self.is_torch else xt
                recon = dynamic_data(geometry=x_gt.geometry, frame_fn=frame_fn)
                return recon, metric_fn(recon, x_gt, T=self.T, algo=self)

            frames = [self._prior_map_for_frame(t, requires_grad=False)[0] for t in range(self.T)]
            recon = torch.stack(frames) if self.is_torch else np.stack(frames)
            if x_gt is None:
                print("Ground truth not provided. Skipping metric computation.")
                return recon, None
            return recon, metric_fn(recon, x_gt, T=self.T, algo=self)

    def log_status(self, step, loss):
        if step % getattr(self._config, "save_period", 20) == 0:
            print(f"[Step {step}] Loss: {loss:.4f}")
