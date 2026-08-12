import numpy as np
import torch

from tomosipo_dynamic.DynamicData import dynamic_data, is_dynamic_data
from tsd_algorithms.parallel import MultiGPUEngine
from tsd_algorithms.optim import TSDOptimizer, AdamOptimizer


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

class TSDAlgorithm(MultiGPUEngine):

    # Which frames does each map need? (its temporal scope)
    #   'frame-wise' — only frame t          → any subset of frames, fully parallel
    #   'windowed'   — frame t and t±1       → contiguous chunks, runs on main GPU
    #                  (e.g. temporal TV)      for now (TODO: neighbor exchange)
    #   'global'     — the full sequence     → collected on one GPU, batch variants
    #                  (e.g. video prior)
    # Subclasses override these, a temporal regularizer raises the Γ scope at init.
    prior_map_temporal_scope            = 'frame-wise'
    data_consistency_map_temporal_scope = 'frame-wise'
    hidden_step_temporal_scope          = 'frame-wise'

    # A 'windowed' (neighbor-coupled) Γ is processed in contiguous chunks with a
    # ±R halo, so only chunk+halo frames stay resident (the neighbor case is
    # handled in chunks, not by caching all T like 'global').
    # Both knobs are overridable via config.
    temporal_radius     = 1   # halo width R for the 'windowed' scope (TV: t±1)
    temporal_chunk_size = 2   # active frames processed per chunk

    # Note: Diffusion methods need the full active subsequence every iteration
    # so that all hidden states share the same τ_k (when run() partitions the
    # sequence into chunks, "full" means the current chunk).  This is a
    # synchronization constraint, not frame coupling.
    requires_full_batch = False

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
            self.B = getattr(self._config, "batch_size", A.num_bins)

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
            coupling_regularizers = list(self.image_space_regularizers)
            if self.variant_regularizer is not None:
                coupling_regularizers.append(self.variant_regularizer)
            required_radius = 0
            for p in coupling_regularizers:
                scope = getattr(p, 'temporal_scope', 'frame-wise')
                if TEMPORAL_SCOPE[scope] > TEMPORAL_SCOPE[self.data_consistency_map_temporal_scope]:
                    self.data_consistency_map_temporal_scope = scope
                if scope != 'frame-wise':
                    required_radius = max(required_radius, getattr(p, 'required_radius', 1))

            self._x_cache = {} # Stays empty unless Γ's scope is widened beyond 'frame-wise'.
            self.temporal_radius = getattr(self._config, 'temporal_radius', self.temporal_radius)
            if required_radius > self.temporal_radius:
                # A coupling term's stencil (e.g. VariantSmoothDiff's
                # order=2, radius 2) is wider than the configured/default halo — widen
                # rather than silently under-collecting neighbors at chunk and
                # multi-GPU block boundaries.
                self.temporal_radius = required_radius
            self.temporal_chunk_size = getattr(self._config, 'temporal_chunk_size', self.temporal_chunk_size)

            # Scheduling state: the active subsequence the solver currently
            # works on (all frames unless run() partitions into chunks, see
            # _frame_chunks), the sweep queue for ordered/shuffled sampling,
            # and a 1-based sweep counter (one epoch = one sweep).
            self._active_frames = list(range(self.T))
            self._sweep_queue = []
            self.epoch = 0

            # Set by upstream_grads each frame; the regularizer terms reuse it.
            self._grad_scale_last = None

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
        if self.prior_map_temporal_scope == 'global':
            # Single-frame reads (evaluate / get_x_dyn) go through the set
            # convention: a global Ψ always receives a list of frames.
            result = self.prior_map([t], state=state, requires_grad=requires_grad)[t]
        else:
            result = self.prior_map(t, state=state, requires_grad=requires_grad)
        x_t, aux_t = result if (isinstance(result, tuple) and len(result) == 2) else (result, None)
        target = self._A.device_for(t)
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

    def _apply_invariant_regularizer(self, scale=None):
        """Add R_theta gradient into the optimizer before step()."""
        scale = self._regularizer_scale() if scale is None else scale
        if self.invariant_regularizer is not None:
            p_inv = self._optimizer.time_invariant_params
            if p_inv:
                g_theta = self.invariant_regularizer.grad_theta(p_inv[0], self)
                self._optimizer.accumulate_grad(0, grads_invariant=[g_theta * scale],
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

        elif 'windowed' in (self.prior_map_temporal_scope,
                            self.data_consistency_map_temporal_scope):
            # Neighbor-coupled Γ (e.g. temporal TV): chunked path with a ±R halo
            # so only chunk+halo frames stay resident instead of all T.
            frame_results = self._windowed_batch(t_list, state)

        else:
            # Fully frame-decomposable: no neighbor coupling, no cache.
            frame_results = {t: self.update_frame(t) for t in t_list}

        self._last_frame_results = frame_results
        self._apply_invariant_regularizer()
        self._opt_vars = self._optimizer.step()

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

        scopes = (self.prior_map_temporal_scope,
                  self.data_consistency_map_temporal_scope,
                  self.hidden_step_temporal_scope)
        # Multi-GPU covers frame-wise Γ (disjoint) and windowed Γ (contiguous
        # blocks + boundary halo exchange).  Global anywhere still collects on
        # the main GPU (single-GPU path) until step 3.
        if (len(self._A.devices) > 1
                and 'global' not in scopes
                and self.prior_map_temporal_scope == 'frame-wise'
                and self.hidden_step_temporal_scope == 'frame-wise'):
            if self._workers is None:
                self._setup_workers()
            return self._multi_gpu_batch(t_list)

        return self._single_gpu_batch(t_list)

    # ---------- downstream gradient ----------

    def downstream_grads(self, x_t, grad_x_t, t, scale=None):
        scale = self._regularizer_scale() if scale is None else scale
        grads_variant = [grad_x_t]
        if self.variant_regularizer is not None and isinstance(self._optimizer, TSDOptimizer):
            p_t = self._optimizer.time_variant_params[t]
            if p_t:
                g_phi = self.variant_regularizer.grad_phi_t(p_t[0], t, self)
                grads_variant = [grad_x_t + g_phi * scale]
        self._optimizer.accumulate_grad(t, grads_invariant=[], grads_variant=grads_variant)

    def grad_scale(self, M_t):
        """Factor applied to every gradient term, data and regularizer alike.

        2/(B*M_t) turns the data term into data_loss = mean((Ax-y)^2).  The
        regularizer gradients carry the same factor, so the weights of
        Eq. objective_reg keep their meaning relative to the data term
        whatever the geometry.  Override (or pass an explicit ``scale``) when
        M_t must not set the balance, e.g. progressive unbinning, where M_t
        halves at every split while the regularizer weight should not move.
        """
        return 2.0 / (self.B * M_t)

    def _regularizer_scale(self):
        """Scale for the parameter-space regularizer terms.

        Normally the factor upstream_grads just used.  Under multi-GPU a rank
        whose share of the batch is empty never calls upstream_grads, yet must
        still apply the same R_theta as every other rank or theta desyncs, so
        fall back to the factor implied by this rank's own y.
        """
        if self._grad_scale_last is None:
            y0 = self._y[self._active_frames[0]]
            self._grad_scale_last = self.grad_scale(
                y0.numel() if self.is_torch else y0.size)
        return self._grad_scale_last

    def upstream_grads(self, x_t, t, scale=None):
        A_t = self._A[t]
        dev = self._A.device_for(t) if self.is_torch else None
        y_t = self._y[t].to(dev, non_blocking=True) if self.is_torch else self._y[t]
        M_t = y_t.numel() if self.is_torch else y_t.size

        scale = self.grad_scale(M_t) if scale is None else scale
        # downstream_grads/_apply_invariant_regularizer reuse this rather than
        # re-fetching y_t (a per-frame pull under DynamicData).
        self._grad_scale_last = scale

        with self.no_grad_ctx:
            pred_t   = A_t(x_t)
            residual = pred_t - y_t
            grad_data = A_t.T(residual)
            grad_data *= scale

            for regularizer in self.image_space_regularizers:
                g_reg = regularizer.grad_x_t(x_t=x_t, t=t, algo=self)
                if isinstance(g_reg, torch.Tensor) or g_reg != 0.0:
                    grad_data.add_(g_reg * scale)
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
        loss = self.data_loss(pred_t, t)
        for regularizer in self.image_space_regularizers:
            loss += float(regularizer.loss_x_t(x_t=x_t, t=t, algo=self))
        return loss

    # ---------- drivers ----------

    def get_opt_vars(self):
        return self._opt_vars

    def get_x_dyn(self):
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
        safe to chunk this way.  Temporal coupling across chunks comes from
        shared stochasticity (deterministic per-step noise seeds), not from
        communication, a windowed Γ term does not couple across boundaries.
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
        for frames in self._frame_chunks():
            self._active_frames = frames
            self._sweep_queue = []
            self._begin_chunk(frames)
            for step_num in range(num_steps):
                self.step(step_num)
        return self.get_x_dyn(), self.get_opt_vars()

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
        # 'global' anywhere (or diffusion's τ_k sync) forces the full ordered
        # subsequence, 'windowed' forces 'ordered' (fresh neighbor cache).
        frames = self._active_frames
        scopes = (self.prior_map_temporal_scope,
                  self.data_consistency_map_temporal_scope,
                  self.hidden_step_temporal_scope)
        if 'global' in scopes or self.requires_full_batch:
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
