from types import SimpleNamespace

import numpy as np
import torch
import yaml

from tsd_algorithms.algo import TSDAlgorithm
from tsd_algorithms.models.load_model import load_diffusion_model
from tsd_algorithms.optim import CGOptimizer


def dict_to_namespace(d):
    """Recursively convert nested dicts/lists into SimpleNamespace.

    Shared helper so clients that build a config programmatically can pass it
    straight to dds()/dds_bench() without rolling their own converter.
    """
    if isinstance(d, dict):
        return SimpleNamespace(**{k: dict_to_namespace(v) for k, v in d.items()})
    if isinstance(d, list):
        return [dict_to_namespace(v) for v in d]
    return d


def load_config(path):
    with open(path) as f:
        return dict_to_namespace(yaml.safe_load(f))


def _beta_schedule(diffusion_cfg):
    n = int(diffusion_cfg.num_diffusion_timesteps)
    schedule = str(diffusion_cfg.beta_schedule).lower()

    if schedule == "linear":
        return np.linspace(diffusion_cfg.beta_start, diffusion_cfg.beta_end, n, dtype=np.float64)

    if schedule == "cosine":
        def alpha_bar(t):
            return np.cos((t + 0.008) / 1.008 * np.pi / 2) ** 2
        return np.asarray([min(1.0 - alpha_bar((i+1)/n) / alpha_bar(i/n), 0.999)
                           for i in range(n)], dtype=np.float64)

    raise NotImplementedError(f"Unknown beta schedule: {diffusion_cfg.beta_schedule}")


def dds(A, y, config_path=None, config=None, x_gt=None, solver=None):
    """Run or resume DDS using the shared TSDAlgorithm backbone.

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
        solver = DDSAlgorithm(A, y, config)

    if not getattr(config, "istest", False):
        # Every frame takes num_sampling_steps reverse steps, |B| frames per iteration.
        recon, _ = solver.run(solver.num_sampling_steps * -(-solver.T // solver.B))
        return (recon, solver) if new_solver else recon

    recon, metrics = solver.evaluate(x_gt)
    return (recon, metrics, solver) if new_solver else (recon, metrics)


class DDSAlgorithm(TSDAlgorithm):
    # Γ runs CG on the clean per-frame parameter, never through Ψ.  No effect
    # while Ψ is frame-wise, declared so that swapping in a coupled prior does
    # not silently widen Γ.
    downstream_differentiates_prior_map = False
    _checkpoint_attrs = ('frame_clock',)   # each frame's position in the reverse trajectory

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

        self.model_batch_size = int(getattr(config.sampling, "model_batch_size", 1))
        self.shared_noise     = bool(getattr(config.sampling, "shared_noise", True))
        self.eta              = float(getattr(config.sampling, "eta", 0.0))
        # Reverse steps taken by each frame.  A frame advances only when it is
        # in the active set, so the schedule never needs every frame at once.
        self.frame_clock = np.zeros(A.num_bins, dtype=np.int64)
        # Base seed for deterministic DDIM noise (eta>0): main and every worker
        # derive identical noise from (seed, step[, frame]), the step being the
        # frame's own clock, so frames at the same step share a shared draw.
        self._noise_seed = int(getattr(config, "seed", 0))

        vol_shape = tuple(A.domain_shape)[1:]
        self.x = (torch.randn(vol_shape).unsqueeze(0).expand(A.num_bins, *vol_shape).clone()
                  if self.shared_noise
                  else torch.stack([torch.randn(vol_shape) for _ in range(A.num_bins)]))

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

        self.model = self._load_model(config)

    def _load_model(self, config):
        model = load_diffusion_model(config.model, config.data, self.device)
        model.eval()
        print(f"[DDS] Loaded diffusion prior from {config.model.ckpt_load_name}")
        return model

    def _denoise(self, x_t, diffusion_t):
        """Tweedie proxy x̂^(0|τ) and ε; x_t sliced along dim 0 for the 2-D model."""
        alpha_t        = self.alphas_cumprod[diffusion_t].to(x_t.device)
        sqrt_alpha     = alpha_t.sqrt()
        sqrt_one_minus = (1.0 - alpha_t).sqrt()
        use_fp16       = bool(getattr(self.config.model, "use_fp16", False))

        x0, eps_out = torch.empty_like(x_t), torch.empty_like(x_t)
        t_batch = torch.empty(self.model_batch_size, device=x_t.device, dtype=torch.long)

        with torch.no_grad():
            for start in range(0, x_t.shape[0], self.model_batch_size):
                stop  = min(start + self.model_batch_size, x_t.shape[0])
                batch = x_t[start:stop].unsqueeze(1)
                eps   = self.model(batch.half() if use_fp16 else batch,
                                   t_batch[:stop - start].fill_(diffusion_t))
                if eps.shape[1] == 2:
                    eps = eps[:, :1]
                eps = eps.float().squeeze(1)
                eps_out[start:stop].copy_(eps)
                x0[start:stop].copy_(
                    ((batch.float().squeeze(1) - sqrt_one_minus * eps) / sqrt_alpha + 1.0)
                    .mul(0.5).clamp(0.0, 1.0)
                )
        return x0, eps_out

    # ---------- backbone overrides ----------

    def grad_scale(self, M_t):
        """Raw likelihood gradient, unscaled, as CGOptimizer's formula expects.

        The 2/B mean-loss factor the base class applies is a gradient-descent
        convention. CG solves a proximal system instead, and its right hand
        side and its matvec have to share one gamma, so the gradient reaching
        it must be A_t^T(A_t x_t - y_t) itself.
        """
        del M_t
        return 1.0

    def current_state(self):
        # s = (θ, {φ_t}, {h_t}) per the unifying framework: θ is empty for DDS,
        # φ_t is the clean estimate x̂_t (refined by CG), h_t is the noisy
        # diffusion state x_t^(τ_k).
        return SimpleNamespace(
            theta=self._optimizer.time_invariant_params,
            phi=self._optimizer.time_variant_params,
            h=self.x,
        )

    def get_hidden_state_flat(self):
        return self.x.detach().cpu().flatten()

    def set_hidden_state_flat(self, flat):
        self.x.copy_(flat.view_as(self.x))

    def prior_map(self, t, state=None, requires_grad=False):
        del requires_grad
        state = state if state is not None else self.current_state()
        k = int(self.frame_clock[t])
        if k >= self.num_sampling_steps:
            return state.h[t].to(self.device, non_blocking=True), None
        i, _ = self.time_pairs[k]
        x0, eps = self._denoise(state.h[t].to(self.device, non_blocking=True), i)
        state.phi[t][0].copy_(x0.detach())   # φ_t ← x̂_t; CG refines it in place
        return x0, {"eps": eps}

    def data_consistency_map(self, t, x_t, aux_t=None, state=None):
        # Base computes g_t into time_variant_grads[t]; CGOptimizer.step() then
        # refines φ_t (= x̂_t, set by prior_map) in update_batch once all frames
        # are processed.
        result = super().data_consistency_map(t, x_t, aux_t, state)
        result["eps"] = aux_t["eps"] if aux_t is not None else None
        return result

    def hidden_step(self, state, frame_results):
        """DDIM/DDPM: advance h_t = x_t^(τ_k) → x_t^(τ_{k+1}) for every active frame."""
        noise_shared = {}   # one shared draw per step, reused by every frame at that step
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
                    if self.shared_noise:
                        if k not in noise_shared:
                            noise_shared[k] = self._ddim_noise(state.h[0].shape, state.h.dtype, k)
                        noise = noise_shared[k]
                    else:
                        noise = self._ddim_noise(state.h[t].shape, state.h.dtype, k, t)
                    noise = noise.to(self.device, non_blocking=True)
                    x_tilde = a * (x_tilde * 2.0 - 1.0) + b * (self.eta * noise + (1.0 - self.eta**2)**0.5 * result["eps"])
                else:
                    x_tilde = a * (x_tilde * 2.0 - 1.0) + b * result["eps"]
            state.h[t].copy_(x_tilde.detach().cpu())
            self.frame_clock[t] += 1
        return self.current_state()

    def _ddim_noise(self, shape, dtype, k, t=None):
        # Deterministic CPU noise from (seed, step[, frame]) so main and every
        # worker generate identical realizations for the same frame and step.
        offset = k if t is None else k * self.T + t
        g = torch.Generator().manual_seed(self._noise_seed + offset)
        return torch.randn(shape, dtype=dtype, generator=g)

    def _begin_chunk(self, frames):
        # Each chunk replays the full reverse trajectory.  The deterministic
        # noise (seed, step[, frame]) gives every chunk identical realizations
        # — that shared stochasticity is what couples the chunks temporally.
        self.frame_clock[np.asarray(frames, dtype=np.int64)] = 0

    def step(self, step_num=None):
        if self._trajectory_done():
            return 0.0, self._select_indices()
        return super().step(step_num if step_num is not None else int(self.frame_clock.min()))

    def _trajectory_done(self):
        return int(self.frame_clock[np.asarray(self._active_frames, dtype=np.int64)].min()) >= self.num_sampling_steps

    def set_eval_mode(self):
        self.model.eval()

    def log_status(self, step, loss):
        if step % getattr(self._config, "save_period", 20) == 0:
            print(f"[DDS] Step {step}, diffusion {int(self.frame_clock.min())}/{self.num_sampling_steps}, loss={loss:.6f}")
