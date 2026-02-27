"""
Data-Driven Sampling (DDS) for Dynamic CT Reconstruction.

Implements diffusion-based sampling with data consistency for time-series of 3D volumes.
Uses smooth TV for z-direction regularization orthogonal to the xy diffusion prior.
"""

import numpy as np
import torch
from types import SimpleNamespace

from .algo import TSDAlgorithm
from .optim import TSDOptimizer
from .prior import SmoothSpatialTV
from .models.load_model import load_diffusion_model


def _dict_to_ns(d):
    """Convert nested dict to SimpleNamespace for attribute access."""
    if isinstance(d, dict):
        return SimpleNamespace(**{k: _dict_to_ns(v) for k, v in d.items()})
    elif isinstance(d, list):
        return [_dict_to_ns(i) for i in d]
    return d


def dds(A, y, config, x_gt=None, solver=None):
    """
    Implements Decomposed Diffusion Sampling algorithm for dynamic CT[Chung, Hyungjin, Suhyeon Lee,
    and Jong Chul Ye. "Decomposed diffusion sampler for accelerating large-scale inverse
    problems." arXiv preprint arXiv:2303.05754 (2023).]

    Adopted from: https://github.com/hyungjin-chung/DDS

    Each frame is a 3D volume processed slice-by-slice with the diffusion model,
    and TV regularization in the z-direction (orthogonal to xy diffusion prior).

    Args:
        A: tomosipo.DynamicOperator - Dynamic projection operator
        y: torch.Tensor - Time series of projection data [T, ...]
        config: dict - Configuration dictionary
        x_gt: torch.Tensor or None - Ground truth for evaluation (optional)
        solver: DDSAlgorithm or None - If None, create new solver; otherwise resume

    Returns:
        If solver was None: (recon, solver)
        If solver was passed: recon
    """
    if isinstance(config, dict):
        config = _dict_to_ns(config)

    torch.manual_seed(config.seed)

    new_solver = solver is None
    if new_solver:
        solver = DDSAlgorithm(A, y, config)

    if not getattr(config, "istest", False):
        recon = solver.run(solver.T_sampling)
        return (recon, solver) if new_solver else recon

    recon, metrics = solver.evaluate(x_gt)
    return (recon, metrics, solver) if new_solver else (recon, metrics)

class DDSAlgorithm(TSDAlgorithm):
    def __init__(self, A, y, config):
        # ========== Diffusion schedule ==========
        self.num_diffusion_timesteps = config.diffusion.num_diffusion_timesteps
        self.T_sampling = config.sampling.T_sampling
        self.eta = config.sampling.eta

        # Compute betas and alphas
        if config.diffusion.beta_schedule == "linear":
            betas = np.linspace(
                config.diffusion.beta_start,
                config.diffusion.beta_end,
                self.num_diffusion_timesteps
            )
        elif config.diffusion.beta_schedule == "cosine":
            def alpha_bar_fn(t):
                return np.cos((t + 0.008) / 1.008 * np.pi / 2) ** 2
            betas = []
            for i in range(self.num_diffusion_timesteps):
                t1 = i / self.num_diffusion_timesteps
                t2 = (i + 1) / self.num_diffusion_timesteps
                beta = 1 - alpha_bar_fn(t2) / alpha_bar_fn(t1)
                betas.append(min(beta, 0.999))
            betas = np.array(betas, dtype=np.float64)
        else:
            raise NotImplementedError(f"Beta schedule {config.diffusion.beta_schedule} not implemented")

        # ========== Setup TV prior (smooth, z-direction) ==========
        lamb = getattr(config.sampling, 'lamb', 0.01)
        tv_prior = SmoothSpatialTV(lam=lamb, axes='z')

        # ========== Initialize x_buf with noise (the "parameters") ==========
        T_frames = A.num_bins
        # A.domain_shape = (T_frames, D, H, W); per-frame volume is (D, H, W).
        # The 2D diffusion model is applied slice-by-slice along depth.
        device = torch.device(f"cuda:{getattr(config, 'gpu_num', 0)}" if torch.cuda.is_available() else "cpu")
        vol_shape = tuple(A.domain_shape)[1:]      # (D, H, W)
        self.model_batch_size = getattr(config.sampling, 'model_batch_size', vol_shape[0])

        initial_noise = torch.randn(*vol_shape, device=device)
        self.x_buf = initial_noise.unsqueeze(0).expand(T_frames, -1, -1, -1).clone()  # [T, D, H, W]

        # ========== Setup optimizer ==========
        # x_buf slices are the time-variant parameters (one 3D volume per frame)
        time_variant_params = [[self.x_buf[t]] for t in range(T_frames)]
        optimizer = DDSOptimizer(
            time_variant_params=time_variant_params,
            dds_algo=self
        )

        # ========== Measurement normalization ==========
        # Scale y so that the reconstruction lies in [0, 1] to match the diffusion
        # model's training range.  Find y_scale via a normalized back-projection:
        #   ones = torch.ones(vol_shape, device=device)
        #   x_approx = A[0].T(y[0]) / A[0].T(A[0](ones)).clamp(min=1e-8)
        #   y_scale = x_approx.max().item()
        y_scale = getattr(config.sampling, 'y_scale', 1.0)
        if y_scale != 1.0:
            y = y / y_scale

        # ========== Initialize base class ==========
        super().__init__(
            A, y,
            optimizer=optimizer,
            prior=tv_prior,
            data_loss=None,
            config=config
        )

        # Batch size = all frames (every diffusion step processes all frames)
        self.B = self.T

        # ========== Diffusion model ==========
        self.model = load_diffusion_model(config.model, config.data, self.device)
        print(f"[DDS] Loaded diffusion prior from {config.model.ckpt_load_name}")

        # ========== Alphas on device ==========
        betas_t = torch.from_numpy(betas).float().to(self.device)
        alphas = 1.0 - betas_t
        self.alphas_cumprod = torch.cumprod(alphas, dim=0)

        # Create sampling schedule (subsample from full schedule)
        skip = self.num_diffusion_timesteps // self.T_sampling
        self.timesteps = list(range(0, self.num_diffusion_timesteps, skip))
        self.timesteps_next = [-1] + self.timesteps[:-1]
        self.timesteps = list(reversed(self.timesteps))
        self.timesteps_next = list(reversed(self.timesteps_next))

        self.gamma = getattr(config.sampling, 'gamma', 1.0)

    def _select_indices(self):
        """Process all frames in order at every diffusion step."""
        return torch.arange(0, self.T, device=self.device)

    def generate_xt(self, t, requires_grad=False):
        """Tweedie denoising: apply 2D model slice-by-slice to 3D volume."""
        if self._optimizer.current_diffusion_idx >= len(self.timesteps):
            return self.x_buf[t].detach()

        i = self.timesteps[self._optimizer.current_diffusion_idx]
        x_t = self.x_buf[t]                                   # (D, H, W)
        D = x_t.shape[0]
        alpha_t = self.alphas_cumprod[i]
        t_tensor = torch.tensor([i], device=self.device)

        with torch.no_grad():
            slices = x_t.unsqueeze(1)                          # (D, 1, H, W)
            x_0_slices = torch.empty_like(slices)
            sqrt_alpha = torch.sqrt(alpha_t)
            sqrt_one_minus_alpha = torch.sqrt(1 - alpha_t)

            for s in range(0, D, self.model_batch_size):
                e = min(s + self.model_batch_size, D)
                batch = slices[s:e]                            # (B, 1, H, W)
                eps = self.model(batch, t_tensor.expand(e - s))
                if eps.shape[1] == 2:                          # learned variance
                    eps = eps[:, :1, :, :]
                x_0_slices[s:e] = (batch - sqrt_one_minus_alpha * eps) / sqrt_alpha

            x_0 = x_0_slices.squeeze(1)                       # (D, H, W)
            # Scale from diffusion space [-1, 1] to CT space [0, 1]
            x_0 = (x_0 + 1.0) / 2.0

        return x_0

    def log_status(self, step, loss):
        """Log progress with diffusion timestep info."""
        if step % getattr(self._config, "save_period", 20) == 0:
            idx = self._optimizer.current_diffusion_idx
            total_steps = len(self.timesteps)
            i = self.timesteps[idx] if idx < total_steps else 0
            print(f"[DDS] Step {step}, Diffusion {idx}/{total_steps} (t={i}), Loss: {loss:.6f}")


class DDSOptimizer(TSDOptimizer):
    """
    Optimizer for DDS: each step() applies DC correction + DDIM transition
    to all frames using stored x_0 estimates and gradients.
    """

    def __init__(self, time_variant_params, dds_algo):
        super().__init__(
            time_invariant_params=[],
            time_variant_params=time_variant_params
        )
        self.dds_algo = dds_algo
        self.current_diffusion_idx = 0
        # Opt in to the base-class frame buffer for storing Tweedie x_0 estimates
        self._init_frame_buf(
            dds_algo.x_buf.shape[1:],
            device=dds_algo.x_buf.device,
            dtype=dds_algo.x_buf.dtype,
        )
        self._noise_buf = torch.empty_like(dds_algo.x_buf[0])  # [D, H, W]
        self._apply_noise = False

    def step(self):
        """Apply DC correction + DDIM transition for all frames, then advance."""
        if self.current_diffusion_idx >= len(self.dds_algo.timesteps):
            return self.time_variant_params

        i = self.dds_algo.timesteps[self.current_diffusion_idx]
        j = self.dds_algo.timesteps_next[self.current_diffusion_idx]
        alpha_t = self.dds_algo.alphas_cumprod[i]

        with torch.no_grad():
            for t in range(self.T):
                if self.time_variant_grads[t] is None:
                    continue
                x_0 = self.frame_buf[t]
                grad = self.time_variant_grads[t][0]
                x_t = self.dds_algo.x_buf[t]

                # DC correction in CT space [0, 1] (x_0 from frame_buf is in [0, 1])
                grad_norm = torch.norm(grad)
                x_0_dc = x_0 - self.dds_algo.gamma * grad / grad_norm.clamp(min=1e-8)

                # Scale corrected estimate back to diffusion space [-1, 1] for DDIM
                x_0_dc_diff = x_0_dc * 2.0 - 1.0

                # DDIM transition (x_t / x_buf lives in diffusion space [-1, 1])
                if j < 0:
                    x_next = x_0_dc_diff
                else:
                    alpha_j = self.dds_algo.alphas_cumprod[j]
                    eps = (x_t - torch.sqrt(alpha_t) * x_0_dc_diff) / torch.sqrt(1 - alpha_t)
                    sigma = (self.dds_algo.eta
                             * torch.sqrt((1 - alpha_j) / (1 - alpha_t))
                             * torch.sqrt(1 - alpha_t / alpha_j))
                    direction_coeff = (1 - alpha_j - sigma**2).clamp(min=0.0)
                    x_next = (torch.sqrt(alpha_j) * x_0_dc_diff
                              + torch.sqrt(direction_coeff) * eps)
                    if sigma > 0 and self._apply_noise:
                        x_next = x_next + sigma * self._noise_buf

                self.dds_algo.x_buf[t] = x_next

        self.current_diffusion_idx += 1
        return self.time_variant_params

    def zero_grad(self):
        """Clear grads; fill noise buffer in-place if needed for this step."""
        super().zero_grad()
        if self.current_diffusion_idx < len(self.dds_algo.timesteps):
            j = self.dds_algo.timesteps_next[self.current_diffusion_idx]
            self._apply_noise = self.dds_algo.eta > 0 and j >= 0
            if self._apply_noise:
                self._noise_buf.normal_()
        else:
            self._apply_noise = False

