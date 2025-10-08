# tsd_algorithms/models/diffunet.py
import os, torch
from guided_diffusion.script_util import create_model

def build(opt):
    """Create the diffusion UNet (or whatever GD uses) from config."""
    mcfg = vars(opt.model_cfg) if hasattr(opt, "model_cfg") else {}
    model = create_model(**mcfg).to(opt.device).eval()
    return model

def load_pretrained(model, opt):
    ckpt = os.path.join(opt.ckpt_dir, opt.ckpt_subdir, opt.ckpt_name) \
           if hasattr(opt, "ckpt_subdir") else os.path.join(opt.ckpt_dir, opt.ckpt_name)
    state = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model

@torch.no_grad()
def predict_noise(model, x, t):
    """Return eps(x_t, t). Ensure t is a per-batch LongTensor."""
    if not torch.is_tensor(t):
        t = torch.full((x.shape[0],), int(t), device=x.device, dtype=torch.long)
    elif t.numel() == 1:
        t = t.view(1).repeat(x.shape[0]).to(x.device, dtype=torch.long)
    else:
        t = t.to(x.device, dtype=torch.long)
    out = model(x, t)                # many GD models output [B,2C,H,W]
    return out[:, :x.shape[1]]       # keep the eps part
'''
def get_betas(opt):
    """Return betas tensor [N] in device dtype; use your existing schedule util if preferred."""
    from tsd_algorithms.diffusion.minimal_utils import get_beta_schedule
    import numpy as np
    betas = get_beta_schedule(
        beta_schedule=opt.diffusion["beta_schedule"],
        beta_start=opt.diffusion["beta_start"],
        beta_end=opt.diffusion["beta_end"],
        num_diffusion_timesteps=opt.diffusion["num_diffusion_timesteps"],
    )
    return torch.from_numpy(betas).to(opt.device)
'''
def make_time_pairs(opt, N):
    """DDIM-style subsampling pairs [(i, i_next)], high->low."""
    T_sampling = getattr(opt, "T_sampling", 50)
    skip = max(1, N // T_sampling)
    times = list(range(0, N, skip))
    times_next = [-1] + times[:-1]
    return list(zip(reversed(times), reversed(times_next)))
