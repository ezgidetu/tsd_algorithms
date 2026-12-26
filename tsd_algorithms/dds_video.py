"""DDS with a video diffusion prior.

Decomposed diffusion sampling with the image prior replaced by a video
diffusion model, which denoises a whole clip of frames in one call. In every
iteration the prior map Ψ estimates the clean frames of a clip from their noisy
diffusion states h_t, the data consistency map Γ refines each estimate with a
few CG steps on its own frame, and the hidden step H advances each h_t by one
DDIM step. Only Ψ couples frames, through the model. Γ and H are framewise and
every frame keeps its own position in the reverse trajectory, so a frame left
out of an iteration waits. A movie longer than one clip is swept clip by clip,
with no coupling between clips.

The model is a TorchScript file, config.model.ckpt_load_name. It maps a noisy
clip of shape (1, C, T, H, W) and the diffusion step to the predicted noise eps
of the same shape, or with 2C channels when it also predicts a variance.
Without a model eps is zero, which leaves the data consistency steps of the
same sampler.
"""

from types import SimpleNamespace

import numpy as np
import torch

from tsd_algorithms.algo import TSDAlgorithm, load_config
from tsd_algorithms.optim import CGOptimizer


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
    if config is None:
        config = load_config(config_path)

    torch.manual_seed(config.seed)
    if not hasattr(config, "device"):
        config.device = y.device if isinstance(y, torch.Tensor) and y.is_cuda else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    new_solver = solver is None
    if new_solver:
        solver = DDSVideoAlgorithm(A, y, config)

    if not getattr(config, "istest", False):
        # Every frame takes num_sampling_steps reverse steps, |B| frames per iteration.
        recon, opt_vars = solver.run(solver.num_sampling_steps * -(-solver.T // solver.B))
        return (recon, opt_vars, solver) if new_solver else (recon, opt_vars)

    recon, metrics = solver.evaluate(x_gt)
    return (recon, metrics, solver) if new_solver else (recon, metrics)


class DDSVideoAlgorithm(TSDAlgorithm):
    """DDS with a video prior. Frame t is x_t, the clean estimate that Ψ
    denoises from the noisy diffusion state h_t and Γ refines against the data.
    There is no time invariant parameter θ, φ_t is the clean estimate x_t, and
    h_t is the hidden state that H advances by one DDIM step."""

    # Ψ scores whole clips, so it is windowed with the clip length as chunk size.
    prior_map_temporal_scope = 'windowed'
    temporal_chunk_size      = 32          # clip length of the shipped model
    temporal_radius          = 0           # clips do not overlap
    # Γ updates φ_t directly and never differentiates through Ψ, so Γ stays framewise.
    downstream_differentiates_prior_map = False
    checkpoint_attributes = ('frame_clock',)   # each frame's position in the reverse trajectory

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
        # Reverse steps taken by each frame. A frame advances only when it is
        # in the active set, so the schedule never needs every frame at once.
        self.frame_clock = np.zeros(A.num_bins, dtype=np.int64)
        # Deterministic noise keyed by (seed, step, frame), so a rank draws only
        # the frames it owns and the values do not depend on the device count.
        # The key includes the global frame index, so chunks draw different
        # noise and are not coupled through it.
        self._noise_seed = int(getattr(config, "seed", 0))

        vol_shape = tuple(A.domain_shape)[1:]
        # The initial h_t, one Gaussian draw for all frames. Drawn on the host
        # so that the values match a single device run exactly, which a CUDA
        # generator would not, then placed where the frames run.
        self.x = torch.randn(A.num_bins, *vol_shape)
        if self.frame_state_residency == 'device':
            self.x = self.x.to(self.device)

        y_scale = float(getattr(config.sampling, "y_scale", 1.0))
        if y_scale != 1.0:
            y = y / y_scale

        gamma   = float(getattr(config.sampling, "gamma", 1.0))
        cg_iter = int(getattr(config.sampling, "cg_iter", 5))
        x0_bufs = [torch.zeros(vol_shape) for _ in range(A.num_bins)]
        # One gamma on both sides of the solve, because grad_scale below hands
        # CGOptimizer the raw likelihood gradient. The operator reaches the
        # solve through the StepContext, so nothing is captured here.
        optimizer = CGOptimizer(
            time_variant_params=[[buf] for buf in x0_bufs],
            gamma=gamma,
            n_iter=cg_iter,
            clamp=(0.0, 1.0),
        )

        super().__init__(A, y, optimizer=optimizer, config=config)
        if self.B < self.T and self.B % self.temporal_chunk_size:
            raise ValueError(f"The prior scores whole clips of {self.temporal_chunk_size} frames, "
                             f"so the active set size must be a multiple of it, got {self.B}.")

        self.model = self._load_model(config)

    def _load_model(self, config):
        ckpt = getattr(config.model, "ckpt_load_name", None) if hasattr(config, "model") else None
        if not ckpt:
            print("[dds_video] No config.model.ckpt_load_name, running with eps = 0, "
                  "the data consistency steps without a learned prior.")
            return None
        model = torch.jit.load(ckpt, map_location=self.device)
        model.eval()
        print(f"[dds_video] Loaded TorchScript video prior from {ckpt}")
        return model

    def _denoise_video(self, x, diffusion_t):
        """Clean estimate of the clip x, shape (T, C, H, W), and the predicted noise."""
        alpha_t        = self.alphas_cumprod[diffusion_t].to(x.device)
        sqrt_alpha     = alpha_t.sqrt()
        sqrt_one_minus = (1.0 - alpha_t).sqrt()

        with torch.no_grad():
            if self.model is None:
                eps = torch.zeros_like(x)
            else:
                c = x.shape[1]
                x_5d = x.unsqueeze(0).permute(0, 2, 1, 3, 4)   # (1, C, T, H, W)
                t_batch = torch.full((1,), diffusion_t, device=x.device, dtype=torch.long)
                eps_5d = self.model(x_5d, t_batch)
                if eps_5d.shape[1] == 2 * c:
                    eps_5d = eps_5d[:, :c]   # the model also predicts a variance
                eps = eps_5d.permute(0, 2, 1, 3, 4).squeeze(0).float()   # (T, C, H, W)
            x0 = (((x - sqrt_one_minus * eps) / sqrt_alpha + 1.0)
                  .mul(0.5).clamp(0.0, 1.0))
        return x0, eps

    def grad_scale(self, M_t):
        """Raw likelihood gradient, unscaled, as CGOptimizer's formula expects.

        The 2/B factor of the mean loss that the base class applies is a
        gradient descent convention. CG solves a proximal system instead, and its right hand
        side and its matvec have to share one gamma, so the gradient reaching
        it must be A_t^T(A_t x_t - y_t) itself.
        """
        del M_t
        return 1.0

    def current_state(self):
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
        """Windowed Ψ, denoises the frames of one clip jointly."""
        del requires_grad
        state = state if state is not None else self.current_state()
        t_list = list(t_list)
        h = state.h[t_list].to(self.device, non_blocking=True)   # (|B|, *vol)
        k = int(self.frame_clock[t_list[0]])   # a clip's frames always step together
        if k >= self.num_sampling_steps:
            return {t: (h[i], None) for i, t in enumerate(t_list)}
        tau, _ = self.time_pairs[k]
        x0, eps = self._denoise_video(h, tau)
        for i, t in enumerate(t_list):
            state.phi[t][0].copy_(x0[i].detach())   # CG refines φ_t in place
        return {t: (x0[i], {"eps": eps[i]}) for i, t in enumerate(t_list)}

    def data_consistency_map(self, t, x_t, aux_t=None, state=None):
        # The base Γ, passing eps on to hidden_step.
        result = super().data_consistency_map(t, x_t, aux_t, state)
        result["eps"] = aux_t["eps"] if aux_t is not None else None
        return result

    def hidden_step(self, state, frame_results):
        """Advance h_t of every active frame by one DDIM step.

        Each frame draws its own noise. The model already couples the frames of
        a clip, so they need not share a noise draw.
        """
        for t, result in frame_results.items():
            k = int(self.frame_clock[t])
            if k >= self.num_sampling_steps:
                continue
            _, j = self.time_pairs[k]
            x_tilde = state.phi[t][0].to(self.device, non_blocking=True)
            if j >= 0:
                alpha = self.alphas_cumprod[j].to(self.device)
                a, b  = alpha.sqrt(), (1.0 - alpha).sqrt()
                if self.eta > 0.0:
                    noise = self._step_noise(state.h[t].shape, state.h.dtype, t)
                    noise = noise.to(self.device, non_blocking=True)
                    x_tilde = a * (x_tilde * 2.0 - 1.0) + b * (self.eta * noise + (1.0 - self.eta**2)**0.5 * result["eps"])
                else:
                    x_tilde = a * (x_tilde * 2.0 - 1.0) + b * result["eps"]
            state.h[t].copy_(x_tilde.detach())
            self.frame_clock[t] += 1
        return self.current_state()

    def _step_noise(self, shape, dtype, t):
        # Host generator, so the values match on every device.
        offset = int(self.frame_clock[t]) * self.T + t
        g = torch.Generator().manual_seed(self._noise_seed + offset)
        return torch.randn(shape, dtype=dtype, generator=g)

    def _begin_partition(self, frames):
        # Each partition replays the full reverse trajectory, so its frames'
        # clocks restart. Its frames still draw their own noise in _step_noise,
        # so partitions stay uncoupled.
        self.frame_clock[np.asarray(frames, dtype=np.int64)] = 0

    def step(self, step_num=None):
        if self._trajectory_done():
            return 0.0, self._select_indices()
        return super().step(step_num if step_num is not None else int(self.frame_clock.min()))

    def _trajectory_done(self):
        return int(self.frame_clock[np.asarray(self._partition, dtype=np.int64)].min()) >= self.num_sampling_steps

    def set_eval_mode(self):
        if self.model is not None:
            self.model.eval()

    def log_status(self, step, loss):
        if step % getattr(self._config, "save_period", 20) == 0:
            print(f"[dds_video] Step {step}, diffusion {int(self.frame_clock.min())}/{self.num_sampling_steps}, loss={loss:.6f}")
