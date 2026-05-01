from types import SimpleNamespace

import numpy as np
import torch

from tsd_algorithms.algo import TSDAlgorithm
from tsd_algorithms.models.load_model import load_diffusion_model
from tsd_algorithms.optim import TSDOptimizer
from tsd_algorithms.prior import SmoothSpatialTV


def _dict_to_ns(d):
    if isinstance(d, dict):
        return SimpleNamespace(**{k: _dict_to_ns(v) for k, v in d.items()})
    if isinstance(d, list):
        return [_dict_to_ns(v) for v in d]
    return d


def _beta_schedule(diffusion_cfg):
    n = int(diffusion_cfg.num_diffusion_timesteps)
    schedule = str(diffusion_cfg.beta_schedule).lower()

    if schedule == "linear":
        return np.linspace(diffusion_cfg.beta_start, diffusion_cfg.beta_end, n, dtype=np.float64)

    if schedule == "cosine":
        def alpha_bar(t):
            return np.cos((t + 0.008) / 1.008 * np.pi / 2) ** 2

        betas = []
        for i in range(n):
            t1 = i / n
            t2 = (i + 1) / n
            betas.append(min(1.0 - alpha_bar(t2) / alpha_bar(t1), 0.999))
        return np.asarray(betas, dtype=np.float64)

    raise NotImplementedError(f"Unknown beta schedule: {diffusion_cfg.beta_schedule}")


def _time_pairs(diffusion_cfg, sampling_cfg):
    n = int(diffusion_cfg.num_diffusion_timesteps)
    n_sampling = int(sampling_cfg.T_sampling)
    skip = max(n // n_sampling, 1)
    times = list(range(0, n, skip))[:n_sampling]
    times_next = [-1] + times[:-1]
    return list(zip(reversed(times), reversed(times_next)))


def dds(A, y, config, x_gt=None, solver=None):
    """Run or resume DDS using the shared TSDAlgorithm backbone."""
    if isinstance(config, dict):
        config = _dict_to_ns(config)

    torch.manual_seed(config.seed)
    if not hasattr(config, "device"):
        config.device = torch.device(
            f"cuda:{getattr(config, 'gpu_num', 0)}" if torch.cuda.is_available() else "cpu"
        )

    new_solver = solver is None
    if new_solver:
        solver = DDSAlgorithm(A, y, config)

    if not getattr(config, "istest", False):
        recon, _ = solver.run(solver.num_sampling_steps)
        return (recon, solver) if new_solver else recon

    recon, metrics = solver.evaluate(x_gt)
    return (recon, metrics, solver) if new_solver else (recon, metrics)


class DDSAlgorithm(TSDAlgorithm):
    def __init__(self, A, y, config):
        self.config = config
        self.device = torch.device(config.device)

        betas = torch.from_numpy(_beta_schedule(config.diffusion)).float().to(self.device)
        self.alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
        self.time_pairs = _time_pairs(config.diffusion, config.sampling)
        self.num_sampling_steps = len(self.time_pairs)

        self.model_batch_size = int(getattr(config.sampling, "model_batch_size", 1))
        self.x = self._initial_noise(A.num_bins, tuple(A.domain_shape)[1:])

        optimizer = DDSOptimizer(
            time_variant_params=[[self.x[t]] for t in range(A.num_bins)],
            algo=self,
        )

        y_scale = float(getattr(config.sampling, "y_scale", 1.0))
        if y_scale != 1.0:
            y = y / y_scale

        prior = SmoothSpatialTV(
            lam=getattr(config.sampling, "lamb", 0.0),
            axes=getattr(config.sampling, "tv_axes", "z"),
        )

        super().__init__(
            A,
            y,
            prior=prior,
            optimizer=optimizer,
            config=config,
        )
        self.B = self.T

        self.model = load_diffusion_model(config.model, config.data, self.device)
        self.model.eval()
        print(f"[DDS] Loaded diffusion prior from {config.model.ckpt_load_name}")

    @staticmethod
    def _initial_noise(num_frames, vol_shape):
        x0 = torch.randn(*vol_shape, dtype=torch.float32)
        return x0.unsqueeze(0).expand(num_frames, *vol_shape).clone()

    def alpha(self, timestep, device=None):
        device = self.device if device is None else device
        if timestep < 0:
            return torch.tensor(1.0, device=device)
        return self.alphas_cumprod[timestep].to(device)

    def generate_xt(self, t, requires_grad=False):
        del requires_grad
        if self._optimizer.current_sampling_idx >= self.num_sampling_steps:
            return self.x[t].to(self.device, non_blocking=True)

        i, _ = self.time_pairs[self._optimizer.current_sampling_idx]
        x_t = self.x[t].to(self.device, non_blocking=True)
        return self._tweedie_estimate(x_t, i)

    def _tweedie_estimate(self, x_t, diffusion_timestep):
        alpha_t = self.alpha(diffusion_timestep, x_t.device)
        sqrt_alpha_t = alpha_t.sqrt()
        sqrt_one_minus_alpha_t = (1.0 - alpha_t).sqrt()

        x0 = torch.empty_like(x_t)
        t_batch = torch.empty(self.model_batch_size, device=x_t.device, dtype=torch.long)
        use_fp16 = bool(getattr(self.config.model, "use_fp16", False))

        with torch.no_grad():
            for start in range(0, x_t.shape[0], self.model_batch_size):
                stop = min(start + self.model_batch_size, x_t.shape[0])
                batch = x_t[start:stop].unsqueeze(1)
                model_in = batch.half() if use_fp16 else batch
                t_cur = t_batch[:stop - start].fill_(diffusion_timestep)

                eps = self.model(model_in, t_cur)
                if eps.shape[1] == 2:
                    eps = eps[:, :1]
                eps = eps.float().squeeze(1)

                x0_diff = (batch.float().squeeze(1) - sqrt_one_minus_alpha_t * eps) / sqrt_alpha_t
                x0[start:stop].copy_(((x0_diff + 1.0) / 2.0).clamp(0.0, 1.0))

        return x0

    def _select_indices(self):
        if self.is_torch:
            return torch.arange(self.T, device=self.device)
        return np.arange(self.T, dtype=np.int64)

    def set_eval_mode(self):
        self.model.eval()

    def log_status(self, step, loss):
        if step % getattr(self._config, "save_period", 20) == 0:
            idx = self._optimizer.current_sampling_idx
            total = self.num_sampling_steps
            print(f"[DDS] Step {step}, diffusion {idx}/{total}, loss={loss:.6f}")


class DDSOptimizer(TSDOptimizer):
    def __init__(self, time_variant_params, algo):
        super().__init__(
            time_invariant_params=[],
            time_variant_params=time_variant_params,
        )
        self.algo = algo
        self.current_sampling_idx = 0
        self.gamma = float(getattr(algo.config.sampling, "gamma", 1.0))
        self.eta = float(getattr(algo.config.sampling, "eta", 0.0))
        self._init_frame_buf(algo.x.shape[1:], device="cpu", dtype=algo.x.dtype)

    def step(self):
        if self.current_sampling_idx >= self.algo.num_sampling_steps:
            return self.time_variant_params

        i, j = self.algo.time_pairs[self.current_sampling_idx]
        shared_noise = None
        if self.eta > 0.0 and j >= 0:
            shared_noise = torch.randn_like(self.algo.x[0])

        with torch.no_grad():
            for t in range(self.T):
                if self.time_variant_grads[t] is None:
                    continue

                device = torch.device(self.algo._A.device_for(t))
                x0 = self.frame_buf[t].to(device, non_blocking=True)
                grad = self.time_variant_grads[t][0].to(device, non_blocking=True)
                x0 = (x0 - self.gamma * grad).clamp(0.0, 1.0)

                if j < 0:
                    x_next = x0
                else:
                    x_t = self.algo.x[t].to(device, non_blocking=True)
                    x0_diff = x0 * 2.0 - 1.0
                    alpha_t = self.algo.alpha(i, device)
                    alpha_next = self.algo.alpha(j, device)

                    eps = (x_t - alpha_t.sqrt() * x0_diff) / (1.0 - alpha_t).sqrt().clamp(min=1e-8)
                    noise = shared_noise.to(device, non_blocking=True) if shared_noise is not None else 0.0
                    c1 = (1.0 - alpha_next).sqrt() * self.eta
                    c2 = (1.0 - alpha_next).sqrt() * ((1.0 - self.eta ** 2) ** 0.5)
                    x_next = alpha_next.sqrt() * x0_diff + c1 * noise + c2 * eps

                self.algo.x[t].copy_(x_next.detach().cpu())

        self.current_sampling_idx += 1
        return self.time_variant_params
