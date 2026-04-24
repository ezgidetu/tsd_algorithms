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
        x_dyn, _ = solver.run(solver.T_sampling)
        return (x_dyn, solver) if new_solver else x_dyn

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
        vol_shape = tuple(A.domain_shape)[1:]      # (D, H, W)
        self.model_batch_size = getattr(config.sampling, 'model_batch_size', vol_shape[0])
        # Needed before super().__init__() since DDSOptimizer is constructed here
        # and self.device is only set by the base class.
        device = torch.device(f"cuda:{getattr(config, 'gpu_num', 0)}" if torch.cuda.is_available() else "cpu")

        # Store x_buf on CPU (pinned for fast H2D).  T × vol_shape at float32
        # easily exceeds GPU VRAM for large volumes (e.g. 32×512³ = 16 GB).
        # Gradients are w.r.t. x_0 from generate_xt, never w.r.t. x_buf itself,
        # so x_buf does not need to reside on the GPU between diffusion steps.
        self.x_buf = torch.randn(T_frames, *vol_shape).pin_memory()  # [T, D, H, W] CPU pinned

        # ========== Setup optimizer ==========
        # x_buf slices are the time-variant parameters (one 3D volume per frame)
        time_variant_params = [[self.x_buf[t]] for t in range(T_frames)]
        optimizer = DDSOptimizer(
            time_variant_params=time_variant_params,
            dds_algo=self,
            device=device,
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
            return self.x_buf[t].to(self.device)

        i = self.timesteps[self._optimizer.current_diffusion_idx]
        D = self.x_buf.shape[1]
        alpha_t = self.alphas_cumprod[i]
        t_tensor = torch.tensor([i], device=self.device)
        sqrt_alpha = torch.sqrt(alpha_t)
        sqrt_one_minus_alpha = torch.sqrt(1 - alpha_t)

        # Accumulate results on CPU to avoid holding two D×H×W GPU tensors
        # simultaneously during the slice loop (saves ~1 GB peak GPU memory).
        x_0_cpu = torch.empty_like(self.x_buf[t])  # CPU (D, H, W) float32

        with torch.no_grad():
            for s in range(0, D, self.model_batch_size):
                e = min(s + self.model_batch_size, D)
                # H2D only this slice batch — never the full volume
                batch = self.x_buf[t, s:e].to(self.device, non_blocking=True).unsqueeze(1)
                eps = self.model(batch, t_tensor.expand(e - s))
                if eps.shape[1] == 2:                          # learned variance
                    eps = eps[:, :1, :, :]
                x_0_sl = (batch.squeeze(1) - sqrt_one_minus_alpha * eps.squeeze(1)) / sqrt_alpha
                # Scale from diffusion space [-1, 1] to CT space [0, 1] in-place
                x_0_sl.add_(1.0).div_(2.0)
                x_0_cpu[s:e].copy_(x_0_sl, non_blocking=True)  # D2H immediately

        # Release UNet skip-connection activations from the caching allocator so
        # ASTRA can allocate its internal volume texture for forward projection.
        torch.cuda.empty_cache()
        # Load full x_0 to GPU once for ASTRA forward/backward projection
        return x_0_cpu.to(self.device)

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

    def __init__(self, time_variant_params, dds_algo, device):
        super().__init__(
            time_invariant_params=[],
            time_variant_params=time_variant_params
        )
        self.dds_algo = dds_algo
        self._device = device
        self.current_diffusion_idx = 0
        # frame_buf stores Tweedie x_0 estimates on CPU (same reasoning as x_buf).
        # algo.py fills it via fb[t].copy_(x_t) — a D2H transfer per frame.
        # DDSOptimizer.step() moves each frame to GPU individually for the DDIM update.
        self._init_frame_buf(
            dds_algo.x_buf.shape[1:],
            device="cpu",
            dtype=dds_algo.x_buf.dtype,
        )
        # grad_buf stores per-frame data-consistency gradients on pinned CPU memory.
        # Without this, accumulate_grad() would clone each 512 MB GPU grad tensor,
        # filling T × 512 MB = 16 GB of GPU VRAM before optimizer.step() can clear them.
        T_frames = dds_algo.x_buf.shape[0]
        self._grad_buf = torch.zeros(T_frames, *dds_algo.x_buf.shape[1:]).pin_memory()
        # noise_buf stays on GPU: added to x_next (GPU tensor) inside step()
        self._noise_buf = torch.empty(*dds_algo.x_buf.shape[1:], device=device)
        self._apply_noise = False

    def accumulate_grad(self, t, grads_invariant, grads_variant):
        """Copy gradient from GPU to pinned CPU immediately to avoid GPU accumulation."""
        if grads_variant and grads_variant[0] is not None:
            g = grads_variant[0]
            if isinstance(g, torch.Tensor):
                self._grad_buf[t].copy_(g)  # blocking D2H — CPU buf must be ready before step()
            else:
                self._grad_buf[t].fill_(g)
        # Point time_variant_grads at the CPU slice (not a GPU clone).
        self.time_variant_grads[t] = [self._grad_buf[t]]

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
                dev = self._device
                x_0 = self.frame_buf[t].to(dev, non_blocking=True)         # CPU pinned → GPU
                grad = self.time_variant_grads[t][0].to(dev, non_blocking=True)  # CPU pinned → GPU
                x_t = self.dds_algo.x_buf[t].to(dev, non_blocking=True)    # CPU pinned → GPU

                # DC correction in CT space [0, 1] (x_0 from frame_buf is in [0, 1])
                grad_norm = torch.norm(grad)
                x_0_dc = x_0 - self.dds_algo.gamma * grad / grad_norm.clamp(min=1e-8)

                # Scale corrected estimate back to diffusion space [-1, 1] for DDIM
                x_0_dc_diff = x_0_dc * 2.0 - 1.0

                # DDIM transition (x_t / x_buf lives in diffusion space [-1, 1]).
                # At the final step (j < 0) store CT-space x_0_dc [0,1] directly —
                # x_buf is only read back via generate_xt after all steps complete,
                # so the diffusion-space invariant no longer applies.
                if j < 0:
                    x_next = x_0_dc  # CT space [0, 1] — final reconstruction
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

                self.dds_algo.x_buf[t].copy_(x_next.cpu())  # D2H back to pinned CPU buf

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

