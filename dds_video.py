"""DDS with a video diffusion prior — self-contained, does not subclass DDSAlgorithm.

Frame-wise DDS (dds.py) applies an image diffusion model independently per
frame, so its T hidden states x_t^(tau_k) only couple through explicit
heuristics (e.g. reusing one noise draw across frames). Here the prior map
Psi scores the whole active clip jointly in a single model call — coupling
already comes from the model's own cross-frame attention (video_diffusion_
training/model.py's TemporalSelfAttention) — so none of that frame-coupling
machinery applies. The hidden state h is one genuine (T, C, H, W)
spatiotemporal tensor, and every DDIM step draws one ordinary per-voxel-
independent noise sample for it, exactly as a single image model would for
its (C, H, W) tensor. There is no shared/independent-noise distinction to
configure.

Only Psi (prior_map) is coupled. The data-consistency map Gamma and the
hidden step H stay frame-wise: Gamma runs its M-step CG update independently
per frame, and H advances every x_t^(tau_k) -> x_t^(tau_{k+1}) by DDIM with
the same (tau_k, tau_{k+1}) pair for all t (requires_full_batch keeps every
hidden state on the same tau_k). This module implements exactly that split,
importing only the generic building blocks (TSDAlgorithm, CGOptimizer) that
mirt.py/tddip.py also import — nothing from dds.py.

When T exceeds the model's clip length (or VRAM), set
``config.max_active_frames`` to the clip length: run() then solves the
sequence in contiguous chunks, each replaying the full reverse trajectory
with identical per-step noise draws (deterministic from (seed, step)) —
that shared stochasticity is what couples the chunks temporally.

Model contract (see DDSVideoAlgorithm._load_model / ._denoise_video):
    x_5d = x.unsqueeze(0).permute(0, 2, 1, 3, 4)   # (T,C,H,W) -> (1,C,T,H,W)
    eps  = model(x_5d, t_batch)                    # t_batch: (1,) long
    eps: (1, C, T, H, W), or (1, 2*C, T, H, W) if the model predicts a
    variance alongside eps (only the first C channels are then used).

``config.model.ckpt_load_name`` must point at a **TorchScript** archive
(``torch.jit.trace``/``torch.jit.script`` + ``torch.jit.save``) implementing
that contract. ``_load_model`` just does ``torch.jit.load`` — the bundle
carries its own compiled forward graph, so tsd_algorithms never imports (or
vendors) the model's Python source. See
video_diffusion_training/convert_to_torchscript.py for a state_dict ->
TorchScript converter.

With no ``config.model.ckpt_load_name`` set, this runs with eps≡0 (pure CG
data consistency, no learned prior) and prints a warning so that fallback is
never silent.
"""

from types import SimpleNamespace

import numpy as np
import torch
import yaml

from tsd_algorithms.algo import TSDAlgorithm
from tsd_algorithms.optim import CGOptimizer


def dict_to_namespace(d):
    """Recursively convert nested dicts/lists into SimpleNamespace."""
    if isinstance(d, dict):
        return SimpleNamespace(**{k: dict_to_namespace(v) for k, v in d.items()})
    if isinstance(d, list):
        return [dict_to_namespace(v) for v in d]
    return d


def load_config(path):
    # YAML is UTF-8 by spec, and the configs carry non-ASCII in their comments,
    # so do not let the locale pick the codec.
    with open(path, encoding="utf-8") as f:
        return dict_to_namespace(yaml.safe_load(f))


def _beta_schedule(diffusion_cfg):
    n = int(diffusion_cfg.num_diffusion_timesteps)
    schedule = str(diffusion_cfg.beta_schedule).lower()

    if schedule == "linear":
        return np.linspace(diffusion_cfg.beta_start, diffusion_cfg.beta_end, n, dtype=np.float64)

    if schedule == "cosine":
        def alpha_bar(t):
            return np.cos((t + 0.008) / 1.008 * np.pi / 2) ** 2
        return np.asarray([min(1.0 - alpha_bar((i + 1) / n) / alpha_bar(i / n), 0.999)
                           for i in range(n)], dtype=np.float64)

    raise NotImplementedError(f"Unknown beta schedule: {diffusion_cfg.beta_schedule}")


def dds_video(A, y, config_path=None, config=None, x_gt=None, solver=None):
    """Run or resume DDS-with-a-video-prior using the shared TSDAlgorithm backbone.

    ``config`` may be a SimpleNamespace, a (possibly nested) dict, or omitted
    in favour of ``config_path`` to a YAML file.
    """
    if config is None:
        config = load_config(config_path)
    elif isinstance(config, dict):
        config = dict_to_namespace(config)

    torch.manual_seed(config.seed)
    if not hasattr(config, "device"):
        config.device = torch.device(
            f"cuda:{getattr(config, 'gpu_num', 0)}" if torch.cuda.is_available() else "cpu"
        )

    new_solver = solver is None
    if new_solver:
        solver = DDSVideoAlgorithm(A, y, config)

    if not getattr(config, "istest", False):
        recon, _ = solver.run(solver.num_sampling_steps)
        return (recon, solver) if new_solver else recon

    recon, metrics = solver.evaluate(x_gt)
    return (recon, metrics, solver) if new_solver else (recon, metrics)


class DDSVideoAlgorithm(TSDAlgorithm):
    requires_full_batch = True             # every hidden state must share the same τ_k
    # Ψ scores a clip jointly, so it reaches past its own frame but never needs
    # the whole sequence: that is the windowed scope, with the clip length as the
    # chunk size, declared exactly as a temporal regularizer declares its own.
    # A movie no longer than one clip is then the degenerate case of a single
    # chunk, and a longer one is swept in clip-sized chunks that the engine can
    # spread over the devices in contiguous blocks.
    prior_map_temporal_scope = 'windowed'
    temporal_chunk_size      = 32          # clip length of the pretrained model
    temporal_radius          = 0           # chunks do not overlap
    # Γ optimizes the clean per-frame parameter directly (Eq. dds), so nothing
    # backpropagates through Ψ and the coupling stays confined to the prior map.
    # Without this the conservative default would widen Γ to global as well and
    # serialize a data-consistency step that is genuinely frame-wise.
    downstream_differentiates_prior_map = False

    def __init__(self, A, y, config):
        self.config = config
        self.device = torch.device(config.device)

        betas = torch.from_numpy(_beta_schedule(config.diffusion)).float().to(self.device)
        self.alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)

        n_steps = int(config.diffusion.num_diffusion_timesteps)
        skip    = max(n_steps // int(config.sampling.T_sampling), 1)
        times   = list(range(0, n_steps, skip))[:int(config.sampling.T_sampling)]
        self.time_pairs = list(zip(reversed(times), reversed([-1] + times[:-1])))
        self.num_sampling_steps = len(self.time_pairs)

        self.eta = float(getattr(config.sampling, "eta", 0.0))
        self.current_sampling_idx = 0
        # Deterministic per-step noise, keyed only by (seed, step) — h is one
        # (T,*vol) tensor drawn in a single call, so every element already
        # gets its own independent sample; no per-frame key is needed. Fixing
        # the seed per step is what makes max_active_frames chunk replays
        # (_begin_chunk) share identical draws, which is what couples chunks.
        self._noise_seed = int(getattr(config, "seed", 0))

        vol_shape = tuple(A.domain_shape)[1:]
        # h^(τ_0): one spatiotemporal Gaussian draw.  Drawn on the host so the
        # values match a single-device run exactly (a CUDA generator would not),
        # then placed where the frames run, so advancing h_t costs no host round
        # trip.  A rank only ever touches the frames it owns.
        self.x = torch.randn(A.num_bins, *vol_shape)
        if self.frame_state_residency == 'device':
            self.x = self.x.to(self.device)

        y_scale = float(getattr(config.sampling, "y_scale", 1.0))
        if y_scale != 1.0:
            y = y / y_scale

        gamma   = float(getattr(config.sampling, "gamma", 1.0))
        cg_iter = int(getattr(config.sampling, "cg_iter", 5))
        x0_bufs = [torch.zeros(vol_shape) for _ in range(A.num_bins)]
        # gamma_cg compensates TSDAlgorithm.upstream_grads's 2.0/(self.B * M_t)
        # mean-loss normalization (a gradient-descent convention, not
        # CGOptimizer's proximal formula, which needs the RAW gradient
        # A_t^T(A_t x_t - y_t) per its own docstring). DDS forces the full
        # batch every step, so self.B == A.num_bins == T; M_t is the
        # per-frame measurement count. gamma_cg belongs ONLY on the rhs
        # (CGOptimizer.gamma): it cancels B, M_t and the 2 exactly, leaving
        # rhs = -gamma_user·A_t^T(A_t x_t - y_t), the raw likelihood gradient
        # that the damped solve (I + gamma_user·A_t^T A_t) delta_t = rhs expects.
        # The matvec's own (I + λ·A^T A) identity-vs-data weighting must use the
        # RAW gamma_user, not gamma_cg — gamma_cg is B*M_t times larger (a pure
        # normalization artifact, unrelated to how much to trust the data), and
        # using it there collapses CG's step size to ~1e-11, freezing the solve
        # (confirmed empirically: residual unchanged after 20 iterations).
        M_t = y[0].numel()
        gamma_cg = gamma * A.num_bins * M_t
        optimizer = CGOptimizer(
            time_variant_params=[[buf] for buf in x0_bufs],
            matvec_fn=lambda t, x: x + gamma * self._A[t].T(self._A[t](x)),
            gamma=gamma_cg,
            n_iter=cg_iter,
            clamp=(0.0, 1.0),
            device_fn=lambda t: self.device_for(t),
        )

        super().__init__(A, y, optimizer=optimizer, config=config)

        self.model = self._load_model(config)

    def _load_model(self, config):
        ckpt = getattr(config.model, "ckpt_load_name", None) if hasattr(config, "model") else None
        if not ckpt:
            print("[dds_video] WARNING: no config.model.ckpt_load_name set — "
                  "running with eps≡0 (no learned prior, CG data-consistency only).")
            return None
        model = torch.jit.load(ckpt, map_location=self.device)
        model.eval()
        print(f"[dds_video] Loaded TorchScript video prior from {ckpt}")
        return model

    def _denoise_video(self, x, diffusion_t):
        """Joint Tweedie proxy for the whole active clip x, shape (T, C, H, W)."""
        alpha_t        = self.alphas_cumprod[diffusion_t].to(x.device)
        sqrt_alpha     = alpha_t.sqrt()
        sqrt_one_minus = (1.0 - alpha_t).sqrt()

        with torch.no_grad():
            if self.model is None:
                eps = torch.zeros_like(x)
            else:
                c = x.shape[1]
                x_5d = x.unsqueeze(0).permute(0, 2, 1, 3, 4)   # (T,C,H,W) -> (1,C,T,H,W)
                t_batch = torch.full((1,), diffusion_t, device=x.device, dtype=torch.long)
                eps_5d = self.model(x_5d, t_batch)
                if eps_5d.shape[1] == 2 * c:
                    eps_5d = eps_5d[:, :c]   # learn_sigma: drop predicted-variance channels
                eps = eps_5d.permute(0, 2, 1, 3, 4).squeeze(0).float()   # -> (T, C, H, W)
            x0 = (((x - sqrt_one_minus * eps) / sqrt_alpha + 1.0)
                  .mul(0.5).clamp(0.0, 1.0))
        return x0, eps

    # ---------- backbone overrides ----------

    def current_state(self):
        # s = (θ, {φ_t}, {h_t}): θ is empty for DDS, φ_t is the CG-refined
        # clean estimate x̂_t, h_t is the noisy diffusion state x_t^(τ_k).
        return SimpleNamespace(
            theta=self._optimizer.time_invariant_params,
            phi=self._optimizer.time_variant_params,
            h=self.x,
        )

    def get_hidden_state_flat(self):
        return self.x.detach().cpu().flatten()

    def set_hidden_state_flat(self, flat):
        self.x.copy_(flat.view_as(self.x))

    def prior_map(self, t_list, state=None, requires_grad=False):
        """Global Ψ: receives the active set, denoises those frames jointly."""
        del requires_grad
        state = state if state is not None else self.current_state()
        t_list = list(t_list)
        h = state.h[t_list].to(self.device, non_blocking=True)   # (|B|, *vol)
        if self.current_sampling_idx >= self.num_sampling_steps:
            return {t: (h[i], None) for i, t in enumerate(t_list)}
        tau, _ = self.time_pairs[self.current_sampling_idx]
        x0, eps = self._denoise_video(h, tau)
        for i, t in enumerate(t_list):
            state.phi[t][0].copy_(x0[i].detach())   # φ_t ← x̂_t; CG refines in place
        return {t: (x0[i], {"eps": eps[i]}) for i, t in enumerate(t_list)}

    def data_consistency_map(self, t, x_t, aux_t=None, state=None):
        # Frame-wise Γ (base upstream/downstream_grads); carry eps through to
        # hidden_step, which the base implementation would otherwise drop.
        result = super().data_consistency_map(t, x_t, aux_t, state)
        result["eps"] = aux_t["eps"] if aux_t is not None else None
        return result

    def hidden_step(self, state, frame_results):
        """DDIM: advance h_t = x_t^(τ_k) → x_t^(τ_{k+1}) for every active frame.

        One noise tensor is drawn for the whole hidden state (every element
        independent, like any single-image sampler's own (C,H,W) draw) — Ψ's
        cross-frame attention already supplies the temporal coupling, so
        frames don't additionally need to share a noise realization.
        """
        _, j = self.time_pairs[self.current_sampling_idx]
        if j >= 0:
            alpha = self.alphas_cumprod[j].to(self.device)
            a, b  = alpha.sqrt(), (1.0 - alpha).sqrt()
            if self.eta > 0.0:
                # Drawn at full sequence shape so every rank sees the same values
                # a single device would, then only this rank's frames are moved:
                # at four devices that is a quarter of the traffic, same numbers.
                noise_all = self._step_noise(state.h.shape, state.h.dtype)
                local     = sorted(frame_results)
                noise     = noise_all[local].to(self.device, non_blocking=True)
                noise_at  = {t: i for i, t in enumerate(local)}
        for t, result in frame_results.items():
            x_tilde = state.phi[t][0].to(self.device, non_blocking=True)
            if j >= 0:
                if self.eta > 0.0:
                    x_tilde = a * (x_tilde * 2.0 - 1.0) + b * (self.eta * noise[noise_at[t]] + (1.0 - self.eta**2)**0.5 * result["eps"])
                else:
                    x_tilde = a * (x_tilde * 2.0 - 1.0) + b * result["eps"]
            state.h[t].copy_(x_tilde.detach())
        self.current_sampling_idx += 1
        return self.current_state()

    def _step_noise(self, shape, dtype):
        g = torch.Generator().manual_seed(self._noise_seed + self.current_sampling_idx)
        return torch.randn(shape, dtype=dtype, generator=g)

    def _begin_chunk(self, frames):
        # Each chunk replays the full reverse trajectory; resetting the step
        # counter is what makes _step_noise reproduce the same draws per
        # chunk (the shared stochasticity that couples chunks temporally).
        del frames
        self.current_sampling_idx = 0

    def step(self, step_num=None):
        if self.current_sampling_idx >= self.num_sampling_steps:
            return 0.0, self._select_indices()
        return super().step(step_num if step_num is not None else self.current_sampling_idx)

    def set_eval_mode(self):
        if self.model is not None:
            self.model.eval()

    def log_status(self, step, loss):
        if step % getattr(self._config, "save_period", 20) == 0:
            print(f"[dds_video] Step {step}, diffusion {self.current_sampling_idx}/{self.num_sampling_steps}, loss={loss:.6f}")
