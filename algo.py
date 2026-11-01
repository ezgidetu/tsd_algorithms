import os

import numpy as np
import torch

from tomosipo_dynamic.DynamicData import dynamic_data, is_dynamic_data
from tsd_algorithms.parallel import MultiGPUEngine
from tsd_algorithms.optim import TSDOptimizer, AdamOptimizer, StepContext


# ---------------------------------------------------------------------------
# TSDAlgorithm base class
# ---------------------------------------------------------------------------
# The three maps Ψ (prior_map), 
# Γ (data_consistency_map = upstream_grads + downstream_grads)
# and H (hidden_step), plus drivers.  All worker-process / gradient-exchange
# machinery lives in parallel.py (MultiGPUEngine).
# ---------------------------------------------------------------------------

# Temporal scopes, ordered: a map with 'global' scope is "more coupled"
# than a 'windowed' one, which is more coupled than 'frame-wise'.
TEMPORAL_SCOPE = {'frame-wise': 0, 'windowed': 1, 'global': 2}


def interp_frames(values, old_c, new_c):
    """Per-frame values given at frame center times old_c, linearly
    interpolated at new_c and extrapolated linearly beyond the two end frames."""
    if len(values) == 1:
        return [values[0] * 1 for _ in new_c]
    j = np.clip(np.searchsorted(old_c, new_c), 1, len(old_c) - 1)
    w = (new_c - old_c[j - 1]) / (old_c[j] - old_c[j - 1])
    return [values[a - 1] + float(wa) * (values[a] - values[a - 1]) for a, wa in zip(j, w)]

class TSDAlgorithm(MultiGPUEngine):

    # Which frames does each map need? (its temporal scope, the map's reach)
    #   'frame-wise'  only frame t. Any active set, frames dealt round robin.
    #   'windowed'    a bounded window. The active set is evaluated in blocks of
    #                 temporal_chunk_size frames plus temporal_radius neighbors
    #                 on either side, and each device gets one contiguous run.
    #                 Covers a stencil (temporal TV, radius 1, free block size)
    #                 and a clip prior (block size = clip length, radius 0).
    #   'global'      the whole sequence. Every frame in every iteration, all
    #                 collected on one device.
    # Subclasses override these, a temporal regularizer raises the Γ scope at init.
    prior_map_temporal_scope            = 'frame-wise'
    data_consistency_map_temporal_scope = 'frame-wise'
    hidden_step_temporal_scope          = 'frame-wise'

    # Does Γ's downstream half differentiate through the prior map?
    #
    # Γ has two halves that widen from different sources.  The upstream half
    # A_t^T(A_t x_t - y_t) is an explicit adjoint and A never couples frames, so
    # the data term is frame-wise for every method and only an image-space
    # regularizer can widen it.  The downstream half routes that gradient into
    # the parameters, and if it does so by backpropagating through Ψ then one
    # backward pass spans every frame Ψ coupled, so Γ inherits Ψ's scope.
    #
    # True for methods that pull the gradient back through the generative map
    # (SAMCIRT through M_t, TD-DIP through G_theta, DPS through the Tweedie
    # Jacobian).  False for methods that optimize the clean per-frame parameter
    # directly and never touch Ψ in the backward pass (DDS).  It only has an
    # effect when Ψ itself is coupled (e.g., video prior).
    #
    # Defaults to True so that a method which never considers the question is
    # serialized and correct rather than silently parallelized and wrong.
    downstream_differentiates_prior_map = True

    # A 'windowed' (neighbor-coupled) Γ is processed in contiguous chunks with a
    # ±R halo, so only chunk+halo frames stay resident (the neighbor case is
    # handled in chunks, not by caching all T like 'global').
    # Both knobs are overridable via config.
    temporal_radius     = 1   # halo width R for the 'windowed' scope (TV: t±1)
    temporal_chunk_size = 2   # active frames processed per chunk

    # Where a frame's own state lives.
    #
    #   'device' — time-variant parameters sit on device_for(t), the same device
    #              the frame's work runs on.  Nothing crosses the host bus in a
    #              step.  This is the default and what a method should want.
    #   'host'   — they stay on the host and are streamed to the device each
    #              step.  Correct only when the sequence cannot fit, since every
    #              frame then costs a host round trip per iteration, and those
    #              round trips do not parallelise: several processes issuing them
    #              at once queue behind the driver's staging path, so a method
    #              declaring 'host' will not scale across devices however little
    #              it communicates.
    #
    # The backbone places the state, so a method does not decide this by where
    # it happens to allocate a buffer.
    frame_state_residency = 'device'

    # Scalar solver state outside the optimizer and the hidden state that a
    # checkpoint must carry (e.g. a diffusion method's position in its reverse
    # trajectory).  Saved and restored by name in save_state / load_state.
    _checkpoint_attrs = ()

    def __init__(
            self,
            A,
            y,
            *,
            image_space_regularizer=None,
            variant_regularizer=None,
            invariant_regularizer=None,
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
            # Active set size B: which frames contribute this iteration.  This
            # is the mathematical quantity of Eq. active-set, it changes what is
            # computed.  The old name is still honoured so existing configs
            # keep working.
            self.B = getattr(self._config, "active_set_size",
                             getattr(self._config, "batch_size", A.num_bins))

            if is_dynamic_data(self._y):
                # Streaming y: frames are pulled on demand via self._y[t], so
                # host residency stays O(active frames) instead of O(T). 
                self.backend = ("torch" if isinstance(self._y[0], torch.Tensor)
                                else "numpy")
            elif isinstance(self._y, torch.Tensor):
                self.backend = "torch"
                if self._y.device.type == "cpu" and not self._y.is_pinned():
                    self._y = self._y.pin_memory()
            elif isinstance(self._y, np.ndarray):
                self.backend = "numpy"
            else:
                raise TypeError(
                    f"Unsupported data type for y: {type(self._y)!r}. "
                    "Expected torch.Tensor, np.ndarray or DynamicData."
                )

            # Auto-wrap plain torch optimizers so the rest of the framework
            # always works with a TSDOptimizer
            if (isinstance(optimizer, torch.optim.Optimizer)
                    and not isinstance(optimizer, TSDOptimizer)):
                optimizer = AdamOptimizer.from_optimizer(optimizer)
            self._optimizer = optimizer
            self._opt_vars = {}
            self.is_torch = self.backend == "torch"
            self.no_grad_ctx = torch.no_grad()

            # R_X of the regularized objective.  May be a single term or a sum
            # of terms (e.g. spatial TV + temporal TV), stored as a list
            # either way, each term declares its own temporal_scope.
            if image_space_regularizer is None:
                image_space_regularizer = []
            elif not isinstance(image_space_regularizer, (list, tuple)):
                image_space_regularizer = [image_space_regularizer]
            self.image_space_regularizers = list(image_space_regularizer)
            self.variant_regularizer = variant_regularizer
            self.invariant_regularizer = invariant_regularizer
            self._data_loss_fn = data_loss
            self.loss_history = []

            self.sums_over_frames = len(self._optimizer.time_invariant_params) > 0

            # An R_X or R_Phi term can widen Γ's temporal scope: temporal TV
            # (R_X) needs neighbor x_t, a neighbor-coupled R_Phi needs
            # neighbor phi_t — either way Γ becomes 'windowed' even when the
            # subclass itself is frame-decomposable.
            # Widening also switches the multi-GPU frame assignment from
            # round-robin to contiguous blocks and enables the boundary-halo
            # exchange (parallel.py:_halo_for_worker), without it, a
            # neighbor-coupled variant_regularizer would silently read stale
            # cross-GPU phi_t with no halo exchange at all.
            # Derive Γ's two halves separately, since they widen from different
            # sources, then keep the combined field as their max because that is
            # what the dispatcher and the windowed path read.
            #   upstream    an R_X term (e.g. temporal TV) reads neighbor x_t
            #   downstream  a neighbor-coupled R_Phi reads neighbor phi_t, and a
            #               downstream that backpropagates through Ψ inherits Ψ's
            #               scope (see downstream_differentiates_prior_map)
            # The data-fidelity term widens neither half.
            required_radius = 0
            upstream_scope   = self.data_consistency_map_temporal_scope
            downstream_scope = self.data_consistency_map_temporal_scope

            for p in self.image_space_regularizers:
                scope = getattr(p, 'temporal_scope', 'frame-wise')
                if TEMPORAL_SCOPE[scope] > TEMPORAL_SCOPE[upstream_scope]:
                    upstream_scope = scope
                if scope != 'frame-wise':
                    required_radius = max(required_radius, getattr(p, 'required_radius', 1))

            if self.variant_regularizer is not None:
                p = self.variant_regularizer
                scope = getattr(p, 'temporal_scope', 'frame-wise')
                if TEMPORAL_SCOPE[scope] > TEMPORAL_SCOPE[downstream_scope]:
                    downstream_scope = scope
                if scope != 'frame-wise':
                    required_radius = max(required_radius, getattr(p, 'required_radius', 1))

            # The third widening source, which a single combined field could not
            # express: a coupled Ψ couples Γ only through the backward pass.
            if (self.downstream_differentiates_prior_map
                    and TEMPORAL_SCOPE[self.prior_map_temporal_scope]
                        > TEMPORAL_SCOPE[downstream_scope]):
                downstream_scope = self.prior_map_temporal_scope

            self.upstream_temporal_scope   = upstream_scope
            self.downstream_temporal_scope = downstream_scope
            self.data_consistency_map_temporal_scope = (
                upstream_scope
                if TEMPORAL_SCOPE[upstream_scope] >= TEMPORAL_SCOPE[downstream_scope]
                else downstream_scope)

            self._x_cache = {} # Stays empty unless Γ's scope is widened beyond 'frame-wise'.
            self.temporal_radius = getattr(self._config, 'temporal_radius', self.temporal_radius)
            if required_radius > self.temporal_radius:
                # A coupling term's stencil (e.g. VariantSmoothDiff's
                # order=2, radius 2) is wider than the configured/default halo — widen
                # rather than silently under-collecting neighbors at chunk and
                # multi-GPU block boundaries.
                self.temporal_radius = required_radius
            self.temporal_chunk_size = getattr(self._config, 'temporal_chunk_size', self.temporal_chunk_size)

            # Does a step actually get dispatched across the devices?  Decided
            # once here, after the chunk size is known, and the single source of
            # truth for both update_batch and device_for.  A coupled Ψ is only
            # defined on a whole chunk, so a sequence of one chunk has nothing
            # to spread: spawning workers would add queue round trips to work
            # that one device does anyway.
            spreadable = (self.prior_map_temporal_scope == 'frame-wise'
                          or self.T > self.temporal_chunk_size)
            self._dispatches_frames = (
                self.is_torch
                and len(self._A.devices) > 1
                and spreadable
                and 'global' not in (self.prior_map_temporal_scope,
                                     self.data_consistency_map_temporal_scope,
                                     self.hidden_step_temporal_scope)
                and self.hidden_step_temporal_scope == 'frame-wise')

            self._install_frame_assignment()
            self._place_frame_state()

            # Scheduling state: the active subsequence the solver currently
            # works on (all frames unless run() partitions into chunks, see
            # _frame_chunks), the sweep queue for ordered/shuffled sampling,
            # and a 1-based sweep counter (one epoch = one sweep).
            self._active_frames = list(range(self.T))
            self._sweep_queue = []
            self.epoch = 0

            # Progress of the current run(): which frame chunk, and how many of
            # its steps are done.  Lets run() continue after load_state.
            self._chunk_idx = 0
            self._chunk_step = 0
            # Calls of rebin on this solver, replayed by load_state so a resumed
            # run has the same frames.
            self._rebins = []

    # ---------- subclass interface ----------

    def current_state(self):
        """Return the mutable solver state used by the hidden step."""
        return self

    def prior_map(self, t, state=None, requires_grad=False):
        """Evaluate the prior map Ψ^(k)(s^(k)).

        ONE method, called at the granularity its temporal scope declares:
          'frame-wise'/'windowed' — called per frame with a single index t,
                                    returns (x_t, aux_t).
          'global'                — called once with the active set (a list of
                                    frame indices), returns {t: (x_t, aux_t)}.
                                    (Single-frame reads for evaluation arrive
                                    as the one-element list [t].)
        aux_t carries auxiliary data for data_consistency_map (Tweedie eps,
        motion Jacobians, ...).

        Default: frame-wise identity — the frame estimate IS the per-frame
        parameter φ_t, i.e. plain unconstrained reconstruction with no
        generative prior (the base downstream_grads routes grad_x_t straight
        to φ_t, the matching identity Jacobian).  Subclasses override with
        their generative map (motion warp, decoder, Tweedie denoiser, ...).
        """
        del state, requires_grad
        return self._optimizer.time_variant_params[t][0], None

    def data_consistency_map(self, t, x_t, aux_t=None, state=None):
        """Apply the data-driven update Γ^(k).

        ONE method, called at the granularity its temporal scope declares:
          'frame-wise'/'windowed' — called per frame: (t, x_t, aux_t, state),
                                    returns {"loss": ...}.
          'global'                — called once with the active set:
                                    (t_list, {t: x_t}, {t: aux_t}, state),
                                    returns {t: result}.

        Default (frame-wise): computes upstream_grads, routes through
        downstream_grads, and accumulates gradients into the optimizer.  The
        invariant parameter update (requiring reduce across all frames) is
        applied by the framework after all per-frame calls complete.
        """
        del aux_t, state
        pred_t, grad_x_t = self.upstream_grads(x_t, t)
        self.downstream_grads(x_t, grad_x_t, t)
        return {"loss": self.data_loss(pred_t, t)}

    def hidden_step(self, state, frame_results):
        """Advance the hidden state h_t^(k+1/2) → h_t^(k+1).

        Data-independent no-op by default.  Override in diffusion-based
        methods to apply DDIM/DDPM using the per-frame proxies and eps
        stored in frame_results.
        """
        del frame_results
        return state

    def set_eval_mode(self):
        pass

    # ---------- flat parameter interface (used by multi-GPU protocol) ----------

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
        grads = []
        for g, p in zip(self._optimizer.get_time_invariant_grads(),
                        self._optimizer.time_invariant_params):
            grads.append((g if g is not None else torch.zeros_like(p.data)).flatten())
        return torch.cat(grads)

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

    # ---------- hidden-state interface (per-frame h_t) ----------
    # Algorithms with hidden state (e.g. DDS's noisy diffusion states) override
    # these so workers receive the initial h_t once at startup.  Thereafter each
    # worker advances its own frames' h_t locally via hidden_step — no per-step
    # sync (Model 1), mirroring how invariant params stay in sync via identical
    # updates.  Stateless algorithms (MIRT, TDDIP) leave the defaults.

    def get_hidden_state_flat(self):
        """All per-frame hidden state as a flat CPU tensor, or None if stateless."""
        return None

    def set_hidden_state_flat(self, flat):
        """Load a flat CPU tensor into the per-frame hidden state (worker init)."""
        pass

    # ---------- core per-frame methods ----------

    def update_frame(self, t):
        state = self.current_state()
        x_t, aux_t = self._prior_map_for_frame(t, requires_grad=True, state=state)
        frame_result = self.data_consistency_map(t, x_t, aux_t, state)
        # Cache x_t whenever Γ reaches beyond its own frame ('windowed'/'global'),
        # regardless of which slot the widening regularizer sits in.
        if self.data_consistency_map_temporal_scope != 'frame-wise':
            self._x_cache[t] = x_t.detach() if isinstance(x_t, torch.Tensor) else x_t
        return frame_result

    def _install_frame_assignment(self):
        """Deal frames to devices once and record the result on the operator.

        The operator is the single store of which device owns which frame, and
        the multi-GPU engine reads it from there.  The dealing itself is decided
        here because it depends on the temporal scopes, which the operator
        cannot know: round robin for framewise maps, whole contiguous chunks
        for coupled ones (_assign_frames).  When the step is not dispatched,
        every frame belongs to the first device, since scattering them would
        only add a host round trip per frame to a device visited in turn.
        """
        n = len(self._A.devices)
        if self._dispatches_frames:
            frame_lists = self._assign_frames(self.T, n)
        else:
            frame_lists = [list(range(self.T))] + [[] for _ in range(n - 1)]
        self._A.assign_frames(frame_lists)

    def _place_frame_state(self):
        """Move each frame's time-variant parameters onto its own device.

        Called once at init, after the scopes and the dispatch decision are
        settled, so device_for(t) already reports where frame t will run.  A
        method that allocated its buffers on the host without thinking about it
        therefore still ends up device-resident.
        """
        if not self.is_torch or self.frame_state_residency != 'device':
            return
        # A process computes on one device, so whatever state it holds lives
        # there.  Its own frames because it computes them, and when dispatching,
        # the main process's copies of the other ranks' frames too: it only
        # mirrors those and folds results back with .to(), so placing them on
        # the owner's GPU just allocated main's memory on devices it never uses.
        home = self._A.frame_lists()[0][0] if self._dispatches_frames else None
        for t, p_list in enumerate(self._optimizer.time_variant_params):
            if t >= self.T:
                break
            target = self.device_for(t if home is None else home)
            for i, p in enumerate(p_list):
                if not isinstance(p, torch.Tensor) or str(p.device) == target:
                    continue
                if p._base is not None:
                    # A view into a tensor the method still holds (a method that
                    # keeps one stacked tensor and hands out its rows).  Replacing it
                    # here would leave the method reading the original while the
                    # optimizer updated a copy, so leave placement to whoever
                    # owns the storage.
                    continue
                p_list[i] = p.detach().to(target).requires_grad_(p.requires_grad)

    @property
    def uses_windowed_batch(self):
        """Does a step go through the chunked windowed path?

        True when Ψ or Γ reaches past its own frame without needing the whole
        sequence.  A prior whose clip is shorter than the sequence is exactly
        this case: it is evaluated once per chunk of temporal_chunk_size frames,
        with a temporal_radius halo, the same way a temporal regularizer widens
        Γ.  Read by the single-process path and by every rank of the multi-GPU
        one, so a step cannot be blocked one way in one place and another way
        elsewhere.
        """
        return 'windowed' in (self.prior_map_temporal_scope,
                              self.data_consistency_map_temporal_scope)

    def device_for(self, t):
        """Device that frame t's work runs on, read from the operator.

        There is one map and it lives on the operator, dealt once by
        _install_frame_assignment.  Inside a dispatched step the main process
        holds rank 0's single-device operator (_as_rank0), so this resolves to
        its own device there, the same way it does in every worker.
        """
        return self._A.device_for(t)

    def step_context(self):
        """What the optimizer is lent for one step(), see optim.StepContext.

        Rebuilt per step rather than stored, so an operator swapped mid-run
        (rebin) is picked up without the optimizer holding a stale reference.
        """
        return StepContext(operator=self._A, device_for=self.device_for)

    def _step_optimizer(self):
        """Apply the optimizer's update, Γ's second half.

        A seam rather than a bare call, so an instrumented subclass can time
        the update in one place instead of shadowing every path that reaches
        it. Both batch paths and both worker paths go through here.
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

    def _prior_map_for_frame(self, t, requires_grad=False, state=None):
        state = self.current_state() if state is None else state
        if self.prior_map_temporal_scope != 'frame-wise':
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

    # ---------- batch helpers ----------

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
            # Globally-coupled path: gather all proxies first, then apply data
            # consistency.  Each map is called at the granularity its scope
            # declares — per frame, or once with the whole active set.
            if self.prior_map_temporal_scope != 'global':
                proxies = {t: self._prior_map_for_frame(t, requires_grad=True, state=state)
                           for t in t_list}
            else:
                proxies = self.prior_map(t_list, state=state, requires_grad=True)
                # A global Psi scores the whole set at once, so every frame comes
                # back on the one device it ran on.  Place x_t on its own frame's
                # device, or Gamma meets a y_t that upstream_grads has already
                # moved to device_for(t).  aux_t is deliberately left where Psi
                # produced it: it is opaque payload the method carries to its own
                # hidden_step, which runs on self.device.  No-op on one device.
                proxies = {t: (self._move_to_frame_device(x_t, self.device_for(t)),
                               aux_t)
                           for t, (x_t, aux_t) in proxies.items()}

            if self.data_consistency_map_temporal_scope != 'frame-wise':
                for t, (x_t, _) in proxies.items():
                    self._x_cache[t] = x_t.detach() if isinstance(x_t, torch.Tensor) else x_t

            if self.data_consistency_map_temporal_scope != 'global':
                frame_results = {t: self.data_consistency_map(t, x_t, aux_t, state)
                                 for t, (x_t, aux_t) in proxies.items()}
            else:
                xs   = {t: x for t, (x, _) in proxies.items()}
                auxs = {t: a for t, (_, a) in proxies.items()}
                frame_results = self.data_consistency_map(t_list, xs, auxs, state)

        elif self.uses_windowed_batch:
            # Neighbor-coupled Γ (e.g. temporal TV): chunked path with a ±R halo
            # so only chunk+halo frames stay resident instead of all T.
            frame_results = self._windowed_batch(t_list, state)

        else:
            # Fully frame-decomposable: no neighbor coupling, no cache.
            frame_results = {t: self.update_frame(t) for t in t_list}

        self._last_frame_results = frame_results
        self._apply_invariant_regularizer()
        self._opt_vars = self._step_optimizer()

        losses = [self._frame_result_loss(r) for r in frame_results.values()]
        return sum(losses) / max(1, len(losses))

    def _windowed_batch(self, t_list, state):
        """Chunked Jacobi for the 'windowed' (neighbor) scope.

        The active set is split into contiguous chunks of ``temporal_chunk_size``,
        each chunk generates its frames plus a ±``temporal_radius`` halo so every
        chunk frame sees both neighbours in ``_x_cache`` when Γ is applied.  The
        cache is dropped between chunks, bounding residency to (chunk + halo)
        volumes rather than all T.  x_t is regenerated from the (pre-step) state
        each chunk, so all frames couple to the same start-of-sweep neighbours
        (Jacobi), the single optimiser step() runs in _single_gpu_batch after
        every chunk's gradients have been accumulated.
        """
        R = self.temporal_radius
        C = max(1, self.temporal_chunk_size)
        order = sorted(t_list)
        frame_results = {}
        for i in range(0, len(order), C):
            chunk = order[i:i + C]
            lo, hi = chunk[0], chunk[-1]
            halo = [t for t in range(lo - R, hi + R + 1) if 0 <= t < self.T]
            if self.prior_map_temporal_scope != 'frame-wise':
                # A coupled Ψ scores the chunk in one call, which is what a
                # pretrained clip model requires: it cannot be asked for one
                # frame at a time.  temporal_chunk_size is then the clip length
                # and the halo is what the model sees beyond the frames it is
                # being asked to produce.
                proxies = self.prior_map(halo, state=state, requires_grad=True)
                proxies = {t: (self._move_to_frame_device(x_t, self.device_for(t)), aux_t)
                           for t, (x_t, aux_t) in proxies.items()}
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

    # ---------- multi-GPU dispatch ----------

    def update_batch(self, t_indices):
        """Run one gradient-accumulation batch.

        Frames go to the multi-GPU workers when every map is 'frame-wise'
        (round-robin assignment, no inter-worker frame communication beyond
        the shared-parameter gradient reduce) or 'windowed' (contiguous
        per-GPU blocks plus a boundary-neighbor halo exchange).  'global'
        anywhere still collects the work on the main GPU instead, leaving the
        other GPUs idle for those steps.
        """
        t_list = [int(t) for t in (t_indices.tolist() if isinstance(t_indices, torch.Tensor) else t_indices)]

        # Multi-GPU covers frame-wise Γ (disjoint) and windowed Γ (contiguous
        # blocks + boundary halo exchange).  Global anywhere still collects on
        # the main GPU (single-GPU path) until step 3, and device_for then keeps
        # the frames there instead of scattering them.
        if self._dispatches_frames:
            if self._workers is None:
                self._setup_workers()
            return self._multi_gpu_batch(t_list)

        return self._single_gpu_batch(t_list)

    # ---------- downstream gradient ----------

    def downstream_grads(self, x_t, grad_x_t, t):
        grads_variant = [grad_x_t]
        if self.variant_regularizer is not None and isinstance(self._optimizer, TSDOptimizer):
            p_t = self._optimizer.time_variant_params[t]
            if p_t:
                g_phi = self.variant_regularizer.grad_phi_t(p_t[0], t, self)
                grads_variant = [grad_x_t + g_phi]
        self._optimizer.accumulate_grad(t, grads_invariant=[], grads_variant=grads_variant)

    def grad_scale(self, M_t):
        """Factor applied to the data-term gradient.

        Default 2/B leaves the data term a sum over the frame's measurements,
        which is what the learning rates and regularizer weights in the configs
        are tuned against.  Set config.normalize_by_measurements to divide by
        M_t as well, making the data term mean((Ax-y)^2) and so independent of
        how many measurements a frame carries.  That matters when M_t moves
        during a run, e.g. progressive unbinning, where it halves at every
        split; it also shrinks the gradient by M_t, so the learning rates must
        be scaled up by the same factor.  Regularizer gradients never carry
        this factor, so their weights keep the meaning they were tuned with.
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
            pred_t   = A_t(x_t)
            residual = pred_t - y_t
            grad_data = A_t.T(residual)
            grad_data *= scale

            for regularizer in self.image_space_regularizers:
                g_reg = regularizer.grad_x_t(x_t=x_t, t=t, algo=self)
                if isinstance(g_reg, torch.Tensor) or g_reg != 0.0:
                    grad_data.add_(g_reg)
            grad_x_t = grad_data
        return pred_t, grad_x_t

    def data_loss(self, pred_t, t):
        dev = self.device_for(t) if self.is_torch else None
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
        loss = self.data_loss(pred_t, t)
        for regularizer in self.image_space_regularizers:
            loss += float(regularizer.loss_x_t(x_t=x_t, t=t, algo=self))
        return loss

    # ---------- drivers ----------

    def get_opt_vars(self):
        return self._opt_vars

    def get_x_dyn(self):
        # Frames a worker owns live on that worker until asked for, so collect
        # them before assembling the sequence.  No-op on one device and on the
        # theta path, where every step already brings them back.
        self.gather_worker_frames()
        return dynamic_data(
            geometry=self._A.time_stacked_volume_geometry,
            frame_fn=lambda t: self._prior_map_for_frame(t, requires_grad=False)[0],
        )

    def _frame_chunks(self):
        """Contiguous partitions of the sequence, each solved independently.

        config.max_active_frames bounds how many frames are in play at once —
        e.g. the clip length of a video diffusion prior when T exceeds what
        the model (or VRAM) can take jointly.  Only legal without a trainable
        shared θ, since independent chunks would each pull it their own way,
        a method with no time-invariant parameter at all (e.g. DDS) is always
        safe to chunk this way.  Nothing is communicated between partitions,
        and a windowed Γ term does not reach across their boundaries.  They
        only share what a method draws from common noise seeds, as frame-wise
        DDS does with shared_noise, while dds_video keys noise per frame and
        leaves its partitions uncoupled.
        """
        n = getattr(self._config, 'max_active_frames', None)
        if n is None or int(n) >= self.T:
            return [list(range(self.T))]
        if self.sums_over_frames:
            raise RuntimeError(
                "max_active_frames needs all shared parameters frozen: "
                "independent chunks would diverge a trainable θ. Use it with "
                "frozen-θ methods only (e.g. diffusion priors)."
            )
        n = int(n)
        return [list(range(s, min(s + n, self.T))) for s in range(0, self.T, n)]

    def _begin_chunk(self, frames):
        """Reset per-trajectory state before solving a chunk (no-op by default).

        Diffusion methods rewind their reverse trajectory here so every chunk
        replays the same schedule with the same deterministic noise.
        """
        del frames

    def run(self, num_steps):
        # After load_state the chunks and steps already done are skipped, so
        # rerunning the same script continues where the saved run stopped.
        # config.checkpoint_path with config.checkpoint_every = n saves the
        # state every n steps.
        path  = getattr(self._config, 'checkpoint_path', None)
        every = getattr(self._config, 'checkpoint_every', None)
        for c, frames in enumerate(self._frame_chunks()):
            if c < self._chunk_idx:
                continue
            self._active_frames = frames
            if self._chunk_step == 0:
                self._sweep_queue = []
                self._begin_chunk(frames)
            for step_num in range(self._chunk_step, num_steps):
                self.step(step_num)
                self._chunk_step = step_num + 1
                if path is not None and every and self._chunk_step % every == 0:
                    self.save_state(path)
            self._chunk_idx, self._chunk_step = c + 1, 0
        # Finished, so a later run() on this instance starts over, as the
        # benchmarks rely on (a warm-up run followed by a timed run).
        self._chunk_idx = 0
        return self.get_x_dyn(), self.get_opt_vars()

    def _check_checkpointable(self):
        if not self.is_torch:
            raise NotImplementedError("save_state/load_state support the torch backend only.")
        if self._dispatches_frames and not self.sums_over_frames:
            # With no shared parameter each rank keeps its own frames and
            # advances their hidden state itself, so main never holds the
            # whole state and a worker would restart its trajectory.
            raise NotImplementedError(
                "save_state/load_state are not supported for a multi-GPU run of "
                "a method without shared parameters (e.g. DDS), run it on one device."
            )

    def save_state(self, path):
        """Write everything a resumed run needs into one file at path.

        Parameters, optimizer state, hidden state, the frame schedule, the
        rebin calls made on this solver and the RNG states, so that on one
        device a resumed run continues bit for bit.
        The file is written under a temporary name and then renamed over path,
        so a run killed while writing still leaves the previous checkpoint.
        """
        self._check_checkpointable()
        state = {
            'theta':        self.get_time_invariant_params_flat().cpu(),
            'phi':          self.get_time_variant_params_flat(),
            'h':            self.get_hidden_state_flat(),
            'optimizer':    self._optimizer.state_dict(),
            'attrs':        {k: getattr(self, k) for k in self._checkpoint_attrs},
            'epoch':        self.epoch,
            'sweep_queue':  list(self._sweep_queue),
            'loss_history': list(self.loss_history),
            'chunk_idx':    self._chunk_idx,
            'chunk_step':   self._chunk_step,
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
        """Restore a checkpoint written by save_state.

        Call it on a freshly built solver, constructed the same way as the
        saved one (same operator, config and seed), before its first step.
        Multi-GPU workers do not exist yet at that point, they spawn on the
        first step and receive the restored state through the one-time sync.
        """
        self._check_checkpointable()
        if self._workers is not None:
            raise RuntimeError(
                "load_state must be called before the first multi-GPU step, "
                "the workers already hold their own copy of the state."
            )
        state = torch.load(path, map_location='cpu', weights_only=False)
        # Same frames as the saved run first, so phi and h fit them.  Older
        # checkpoints carry no record and were never rebinned.
        for args, kwargs in state.get('rebins', []):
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
        self.epoch         = state['epoch']
        self._sweep_queue  = state['sweep_queue']
        self.loss_history  = state['loss_history']
        self._chunk_idx    = state['chunk_idx']
        self._chunk_step   = state['chunk_step']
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
        if any(s != 'frame-wise' for s in scopes):
            raise NotImplementedError(
                "mid-run rebin is implemented for frame-wise scopes only; a "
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
        slots = [interp_frames(s, old_c, new_c) for s in slots]
        self._optimizer.time_variant_params = [[s[t] for s in slots] for t in range(new_T)]
        self._optimizer.time_variant_grads  = [None] * new_T
        self._optimizer.T = new_T

        self.T = new_T
        self.B = new_T if self.B == old_T else min(self.B, new_T)

        self._x_cache = {}
        self._active_frames = list(range(new_T))
        self._sweep_queue = []

        self._install_frame_assignment()
        self._place_frame_state()
        self._teardown_workers()
        self._rebins.append((args, kwargs))

    def _as_index_array(self, frames):
        return (torch.tensor(frames, dtype=torch.long, device=self.device)
                if self.is_torch else np.asarray(frames, dtype=np.int64))

    def _select_indices(self):
        # Active set B^(k) within the active subsequence.  The three maps'
        # temporal scopes constrain it, within that, config.frame_sampling
        # picks the regime:
        #   'random'   — B frames iid with replacement per iteration (SGD,
        #                TD-DIP style, the frame-wise default)
        #   'shuffled' — per-sweep permutation drained in chunks of B
        #                (SGD without replacement)
        #   'ordered'  — sequential contiguous chunks of B per sweep
        # 'global' anywhere forces the full ordered subsequence, 'windowed'
        # forces 'ordered' (fresh neighbor cache).
        frames = self._active_frames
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
                # Multi-GPU: stratified draw — B/n_dev iid frames within each
                # GPU's round-robin block (the DistributedSampler analog), so
                # every rank gets an equal share of the batch each step.  The
                # B % n_dev leftover draws go to a random subset of ranks so no
                # block is systematically favored (matters when B < n_dev).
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
            if self.is_torch:
                idx = torch.randint(0, len(frames), (self.B,), device=self.device)
                return self._as_index_array(frames)[idx]
            idx = np.random.randint(0, len(frames), size=(self.B,))
            return np.asarray(frames, dtype=np.int64)[idx]

        # sweep modes: drain the queue, refill = a new epoch
        if not self._sweep_queue:
            order = list(frames)
            if mode == 'shuffled':
                perm = (torch.randperm(len(order)).tolist() if self.is_torch
                        else np.random.permutation(len(order)).tolist())
                order = [order[i] for i in perm]
            self._sweep_queue = order
            self.epoch += 1
        chunk = self._sweep_queue[:self.B]
        self._sweep_queue = self._sweep_queue[self.B:]
        return self._as_index_array(chunk)

    def step(self, step_num):
        t_idx = self._select_indices()

        self._optimizer.zero_grad()
        avg_loss = float(self.update_batch(t_idx))

        # hidden_step: advance h_t (DDIM for diffusion, no-op for others).
        # update_batch has already called optimizer.step() for the parameter update.
        self.hidden_step(self.current_state(), self._last_frame_results)

        self.loss_history.append(avg_loss)
        self.log_status(step_num, avg_loss)
        return avg_loss, t_idx

    def evaluate(self, x_gt=None, metric_fn=None):
        self.set_eval_mode()

        # With ground truth in hand, metrics come out by default 
        # Pass metric_fn only to override.
        if metric_fn is None:
            from tsd_algorithms.metrics import dynamic_metrics as metric_fn

        with self.no_grad_ctx:
            if is_dynamic_data(x_gt):
                def frame_fn(t):
                    xt, _ = self._prior_map_for_frame(t, requires_grad=False)
                    return xt.detach().cpu().numpy() if self.is_torch else xt
                recon = dynamic_data(geometry=x_gt.geometry, frame_fn=frame_fn)
                return recon, metric_fn(recon, x_gt, T=self.T, algo=self)

            frames = [
                self._prior_map_for_frame(t, requires_grad=False)[0]
                for t in range(self.T)
            ]
            recon  = (torch.stack(frames, dim=0) if self.is_torch
                      else np.stack(frames, axis=0))

            if x_gt is None:
                print("Ground truth not provided. Skipping metric computation.")
                return recon, None
            return recon, metric_fn(recon, x_gt, T=self.T, algo=self)

    def log_status(self, step, loss):
        if step % getattr(self._config, "save_period", 20) == 0:
            print(f"[Step {step}] Loss: {loss:.4f}")
