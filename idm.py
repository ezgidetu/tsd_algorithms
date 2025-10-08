import importlib
import yaml
import gc, torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
from types import SimpleNamespace
from tsd_algorithms.optim import TSDOptimizer
from tsd_algorithms.algo import TSDAlgorithm 
from .unet import SuperResModel, UNetModel, EncoderUNetModel

# code is adapted from ***.

def load_config(path): # TODO: will go to utils.py
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return SimpleNamespace(**cfg)

def idm(A, y, config_path, x_gt=None, solver=None):
    """Implements ***.

    :param A: `tomosipo.DynamicOperator`
        Dynamic projection operator
    :param y: `torch.Tensor`
         Time series of projection data
    :param config_path: str
         Path to configuration YAML
    :param x_gt: `torch.Tensor` or None (optional)
         Ground truth dynamic volume for evaluation (optional)
    :param solver: Solver or None (optional)
         If `solver` is None, create one from scratch; otherwise resume training/
        evaluation on the provided solver instance.
    
    :returns:
      - If solver was None:  (recon_images, avg_psnr, avg_ssim), solver
      - If solver was passed: recon_images, avg_psnr, avg_ssim        
    """ 
    opt = load_config(config_path)
    torch.manual_seed(opt.seed)
    opt.device = y.device if y.is_cuda else f"cuda:{opt.gpu_num}" if torch.cuda.is_available() else "cpu"
    
    model = importlib.import_module(f"tsd_algorithms.models.{opt.model.lower()}")

    new_solver = solver is None
    if new_solver:
        solver = IDMSampler(A, y, model, opt)

    if not opt.istest:
        solver.fit(opt.n_iter)

    out = solver.evaluate(x_gt)
    return (out, solver) if new_solver else out

class ConjugateGradient(TSDOptimizer):
    def __init__(self, time_invariant_params, time_variant_params, init_step_size=None):
        pass

class IDMSampler(TSDAlgorithm):
    def __init__(self, A, y, model, config):        
        self.betas = np.linspace(
            config.diffusion.beta_start,
            config.diffusion.beta_end,
            config.diffusion.num_diffusion_timesteps,
            dtype=np.float64
        )
        self.num_diffusion_timesteps = self.betas.shape[0]
        
        alphas = 1.0 - self.betas
        alphas_cumprod = alphas.cumprod(dim=0)
        alphas_cumprod_prev = torch.cat(
            [torch.ones(1).to(config.device), alphas_cumprod[:-1]], dim=0
        )
        self.alphas_cumprod_prev = alphas_cumprod_prev
        posterior_variance = (
            self.betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        if self.model_var_type == "fixedlarge":
            self.logvar = self.betas.log()
        elif self.model_var_type == "fixedsmall":
            self.logvar = posterior_variance.clamp(min=1e-20).log()

        optimizer = ConjugateGradient()
        loss_fn = torch.nn.MSELoss()

        model = model.build(config)
        ckpt = os.path.join("tsd_algorithms/models/pretrained/", config.ckpt_load_name)
        state = torch.load(ckpt, map_location="cpu")
        _ = model.load_state_dict(state, strict=True)
        del state; gc.collect()
        model.to("cuda")
        model.eval()

        super().__init__(A, y, optimizer, loss_fn, config)

    def generate_xt(self, t, requires_grad: bool = False):
        """
        If requires_grad=True: do ONE prior transition for frame t (advance diffusion).
        If False: return current x_t without advancing (so evaluate() is side-effect free).
        """
        if not requires_grad:
            return self.x_buf[t].detach()

        pair_k, k = self._next_pair(t)
        x = self.x_buf[t]
        if pair_k is None:
            return x.detach()  # already finished schedule

        i, j = pair_k
        x_b = x.unsqueeze(0)                               # [1,C,H,W]
        eps = self.predict_noise(x_b, int(i))
        if eps.shape[1] > x_b.shape[1]:
            eps = eps[:, :eps.shape[1]//2]

        a_i  = compute_alpha(self.betas, torch.tensor([i], device=self.device, dtype=torch.long))
        a_j  = compute_alpha(self.betas, torch.tensor([max(j,0)], device=self.device, dtype=torch.long)) if j>=0 else torch.zeros_like(a_i)

        # Tweedie x0 and DDIM step (η=0 by default)
        x0 = (x_b - (1.0 - a_i).sqrt() * eps) / a_i.sqrt()
        c1 = (1.0 - a_j).sqrt() * self.eta
        c2 = (1.0 - a_j).sqrt() * (1.0 - self.eta**2) ** 0.5
        noise = torch.randn_like(x_b) if (self.eta>0 and j>=0) else 0.0
        x_prev = (a_j.sqrt() * x0) + (c1 * noise) + (c2 * eps) if j>=0 else x0

        self.x_buf[t].copy_(x_prev.squeeze(0).detach())
        self.i_ptr[t] += 1
        self._stash[t] = {"x0": x0.detach(), "eps": eps.detach(), "a_next": a_j.detach()}
        return self.x_buf[t].detach()        
    
    What we are experiencing today is a dialectical reversal: the rallying cry of today’s “post-human” science is no longer mastery, but surprising (contingent, unplanned) emergence.