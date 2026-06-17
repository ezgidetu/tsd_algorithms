
# This file contains code adopted and modified from:
# Source: https://github.com/jaejun-yoo/TDDIP/
# Original file: models/solver.py
# License: Creative Commons BY-NC 4.0 License 

import os
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
import importlib
from tomosipo_dynamic.utils import move_time_to_first, to_numpy
from types import SimpleNamespace
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

class Solver:
    def __init__(self, A, y, model_module, opt):
        self.A = A                  # tomosipo_dynamic.DynamicOperator
        #self.A = DifferentiableDynamicOperator(dynamic_operator=A, num_extra_dims=1)
        self.y = move_time_to_first(y)
        self.opt = opt
        self.device = torch.device(opt.device)

        self.K = A.num_bins     
        self.latent_dim = opt.latent_dim

        # Sample endpoints and interpolate along the line
        z_start = torch.randn(self.latent_dim, device=self.device)
        z_end = torch.randn(self.latent_dim, device=self.device)
        self.z = torch.stack([
            z_start + (z_end - z_start) * (k / (self.K - 1))
            for k in range(self.K)
        ], dim=0)  
        
        self.mapping_net = model_module.MappingNet(opt).to(self.device)
        self.image_net = model_module.Net(opt).to(self.device)

        self.optimizer = optim.Adam(
            list(self.mapping_net.parameters()) +
            list(self.image_net.parameters()),
            lr=opt.lr
        )

        self.loss_fn = nn.MSELoss()

    def fit(self):      
        ckpt_root = getattr(self.opt, 'ckpt_root', './logs/')
        save_period = getattr(self.opt, 'save_period', 100)
        memo = getattr(self.opt, 'memo', '')
        os.makedirs(ckpt_root, exist_ok=True)

        best_loss = float('inf')
        best_state = None
        
        for step in range(self.opt.n_iter):
            B = self.opt.batch_size
            idx_batch = torch.randint(0, self.K, (B,), device=self.device)

            loss = 0.0
            self.optimizer.zero_grad()
            for k in idx_batch:
                z_k = self.z[k]

                input_k = self.mapping_net(z_k).view(1, 1, self.opt.style_size, self.opt.style_size)
                x_k = self.image_net(input_k)
                x_k = x_k.squeeze(0)

                Ak = self.A[k]
                with torch.no_grad():
                    pred_k = Ak(x_k)
                    y_k = self.y[k]
                    residual_k = pred_k - y_k
                    grad_x_k = (2 / B) * Ak.T(residual_k) 
                
                x_k.backward(grad_x_k, retain_graph=True)
                loss += self.loss_fn(pred_k.unsqueeze(0), y_k.unsqueeze(0))
            
            self.optimizer.step()
            loss = loss / B

            # Track best model
            if loss.item() < best_loss:
                best_loss = loss.item()
                best_state = {
                    'mapping_net': self.mapping_net.state_dict(),
                    'image_net': self.image_net.state_dict(),
                    'optimizer': self.optimizer.state_dict(),
                    'step': step + 1,
                }

            # Save periodically
            if (step + 1) % save_period == 0 or (step + 1) == self.opt.n_iter:
                self.save_checkpoint(step + 1, loss.item(), ckpt_root, memo)

        # Restore best model
        if best_state is not None:
            print(f"[Best Model] Restoring model from step {best_state['step']} with best loss {best_loss:.6f}")
            self.mapping_net.load_state_dict(best_state['mapping_net'])
            self.image_net.load_state_dict(best_state['image_net'])
            self.optimizer.load_state_dict(best_state['optimizer'])

        # Save final latent
        latent_name = f"z_final{('_' + memo) if memo else ''}.pt"
        latent_path = os.path.join(ckpt_root, latent_name)
        torch.save(self.z.detach().cpu(), latent_path)
        print(f"[Latent] Final latent saved to {latent_path}")

    @torch.no_grad()
    def evaluate(self, x_gt=None):
        self.image_net.eval()
        self.mapping_net.eval()

        recon_images = torch.stack([
            self.image_net(self.mapping_net(self.z[k]).view(1, 1, self.opt.style_size, self.opt.style_size)).squeeze(0)
            for k in range(self.K)
        ], dim=0)

        if x_gt is None:
            print("Ground truth not provided. Skipping PSNR/SSIM computation.")
            return recon_images

        recon_np = to_numpy(recon_images)
        gt_np = to_numpy(move_time_to_first(x_gt))

        psnr_list, ssim_list = [], []
        for rec, gt in zip(recon_np[:, 0], gt_np):
            psnr_list.append(psnr(gt, rec))
            ssim_list.append(ssim(gt, rec, data_range=gt.max() - gt.min()))

        avg_psnr = sum(psnr_list) / len(psnr_list)
        avg_ssim = sum(ssim_list) / len(ssim_list)

        return recon_images, avg_psnr, avg_ssim
    
    def save_checkpoint(self, step, loss, ckpt_root, memo=""):
        os.makedirs(ckpt_root, exist_ok=True)
        suffix = f"_{memo}" if memo else ""
        ckpt_name = f"ckpt_step{step}{suffix}.pt"
        ckpt_path = os.path.join(ckpt_root, ckpt_name)
        torch.save({
            'step': step,
            'mapping_net': self.mapping_net.state_dict(),
            'image_net': self.image_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'loss': loss,
        }, ckpt_path)
        print(f"[Checkpoint] Step {step} | Loss: {loss:.6f} | Saved to {ckpt_path}")


    def load_checkpoint(self, ckpt_path, load_optimizer=True):
        ckpt = torch.load(ckpt_path, map_location=self.device)
        self.mapping_net.load_state_dict(ckpt['mapping_net'])
        self.image_net.load_state_dict(ckpt['image_net'])

        if load_optimizer:
            self.optimizer.load_state_dict(ckpt['optimizer'])
            for state in self.optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(self.device)
        print(f"[Checkpoint Loaded] Step {ckpt['step']}, Loss {ckpt['loss']:.6f}")
        return ckpt['step']

def load_config(path):
    with open(path, 'r') as f:
        config_dict = yaml.safe_load(f)
    return SimpleNamespace(**config_dict)


def tddip(A, y, config_path, x_gt=None, solver=None):
    """Computes time-dependent deep image prior using: Yoo et al., 2021 (TD-DIP for dynamic MRI).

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
    torch.manual_seed(0)
    opt = load_config(config_path)
    opt.device = f"cuda:{opt.gpu_num}" if torch.cuda.is_available() else "cpu"
    model = importlib.import_module(f"tsd_algorithms.models.{opt.model.lower()}")

    new_solver = solver is None
    if new_solver:
        solver = Solver(A, y, model, opt)

    if not opt.istest:
        solver.fit()

    out = solver.evaluate(x_gt=x_gt)

    if new_solver:
        return out, solver
    else:        
        return out


    
    



