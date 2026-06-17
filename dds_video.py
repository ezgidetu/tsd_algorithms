"""DDS with a video diffusion prior.

The video model scores the active frames jointly, so the prior map Ψ is
globally coupled — the 'global' row of Table 1/3 in CLAUDE.tex: full active
subsequence every iteration, Ψ called once per step with the whole set.
Everything else (per-frame CG data consistency, DDIM hidden step) is
inherited from DDSAlgorithm unchanged.

When T exceeds the model's clip length (or VRAM), set
``config.max_active_frames`` to the clip length: run() then solves the
sequence in contiguous chunks, each replaying the full reverse trajectory
with identical noise (temporal coupling across chunks via shared seeds).

The model call itself is a placeholder until a pretrained video ε_θ is
plugged in.
"""

import torch

from tsd_algorithms.dds import DDSAlgorithm, load_config, dict_to_namespace


def dds_video(A, y, config_path=None, config=None, x_gt=None, solver=None):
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
        solver = VideoDDSAlgorithm(A, y, config)

    if not getattr(config, "istest", False):
        recon, _ = solver.run(solver.num_sampling_steps)
        return (recon, solver) if new_solver else recon

    recon, metrics = solver.evaluate(x_gt)
    return (recon, metrics, solver) if new_solver else (recon, metrics)


class VideoDDSAlgorithm(DDSAlgorithm):

    prior_map_temporal_scope = 'global'   # ε_θ couples all frames

    def _load_model(self, config):
        # TODO: load the pretrained video diffusion model here.
        del config
        return None

    def _denoise_video(self, x, diffusion_t):
        """Joint Tweedie proxy for the whole sequence x of shape (T, *vol)."""
        alpha_t        = self.alphas_cumprod[diffusion_t].to(x.device)
        sqrt_alpha     = alpha_t.sqrt()
        sqrt_one_minus = (1.0 - alpha_t).sqrt()

        with torch.no_grad():
            # ---- placeholder: video diffusion model call -----------------
            # t_batch = torch.full((1,), diffusion_t, device=x.device, dtype=torch.long)
            # eps = self.model(x.unsqueeze(0), t_batch).squeeze(0)   # (T, *vol) jointly
            eps = torch.zeros_like(x)
            # --------------------------------------------------------------
            x0 = (((x - sqrt_one_minus * eps) / sqrt_alpha + 1.0)
                  .mul(0.5).clamp(0.0, 1.0))
        return x0, eps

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
