
# This file contains code adopted and modified from:
# Source: https://github.com/jaejun-yoo/TDDIP/
# Original file: models/basicnet.py
# License: Creative Commons BY-NC 4.0 License 

import os
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
import importlib
from tomosipo_dynamic.torch_support import AutogradDynamicOperator
from tomosipo_dynamic.utils import move_time_to_first, to_numpy
from types import SimpleNamespace
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

class Solver:
    def __init__(self, A, y, model_module, opt):
        #self.A = A                  # tomosipo_dynamic.DynamicOperator
        self.A = AutogradDynamicOperator(dynamic_operator=A, num_extra_dims=1)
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

        for step in range(self.opt.n_iter):
            B = self.opt.batch_size
            idx_batch = torch.randint(0, self.K, (B,), device=self.device)

            loss = 0.0
            for k in idx_batch:
                z_k = self.z[k]

                input_k_flat = self.mapping_net(z_k)
                input_k = input_k_flat.view(1, 1, self.opt.style_size, self.opt.style_size)
                x_k = self.image_net(input_k)

                Ak = self.A[k]
                pred_k = Ak(x_k)

                #pred_k_buf[...] = pred_k

                y_k = self.y[k].unsqueeze(1)
                loss += self.loss_fn(pred_k, y_k)
                #loss += self.loss_fn(pred_k_buf.squeeze(-1), y_k.squeeze(-1))

            loss = loss / B

            self.optimizer.zero_grad()
            loss.backward()  # only tracks image_net + mapping_net
            self.optimizer.step()
            
            # Log progress
            if (step + 1) % save_period == 0 or (step + 1) == self.opt.n_iter:
                print(f"Step {step+1}/{self.opt.n_iter}, Loss: {loss.item():.6f}")
                
                # checkpoint filename
                suffix = f"_{memo}" if memo else ""
                ckpt_name = f"ckpt_step{step+1}{suffix}.pt"
                ckpt_path = os.path.join(ckpt_root, ckpt_name)
                
                torch.save({
                    'step': step+1,
                    'z': self.z.detach().cpu(),
                    'mapping_net': self.mapping_net.state_dict(),
                    'image_net': self.image_net.state_dict(),
                    'optimizer': self.optimizer.state_dict(),
                    'loss': loss.item(),
                }, ckpt_path)
                print(f"Saved checkpoint: {ckpt_path}")

        # Final latent save
        latent_path = os.path.join(ckpt_root, f"z_final{('_'+memo) if memo else ''}.pt")
        torch.save(self.z.detach().cpu(), latent_path)
        print(f"Saved final latent manifold to {latent_path}")

    @torch.no_grad()
    def evaluate(self, x_gt=None):
        self.image_net.eval()
        self.mapping_net.eval()

        recon_images = []

        for k in range(self.K):
            z_k = self.z[k]
            input_k_flat = self.mapping_net(z_k)
            input_k = input_k_flat.view(1, 1, self.opt.style_size, self.opt.style_size)

            x_k = self.image_net(input_k)
            recon_images.append(x_k.squeeze(0))  

        recon_images = torch.stack(recon_images, dim=0)  

        if x_gt is not None:
            recon_np = to_numpy(recon_images)
            gt_np = to_numpy(move_time_to_first(x_gt))

            psnr_list = []
            ssim_list = []

            for k in range(self.K):
                rec = recon_np[k, 0]  # Assuming 1-channel images
                gt = gt_np[k]

                psnr_list.append(psnr(gt, rec))
                ssim_list.append(ssim(gt, rec, data_range=gt.max() - gt.min()))                

            avg_psnr = sum(psnr_list) / len(psnr_list)
            avg_ssim = sum(ssim_list) / len(ssim_list)

            print(f"Avg PSNR: {avg_psnr:.2f}, Avg SSIM: {avg_ssim:.4f}")

            return recon_images, avg_psnr, avg_ssim

        else:
            print("Ground truth not provided. Skipping PSNR/SSIM computation.")
            return recon_images
    
    def load_checkpoint(self, ckpt_path, load_optimizer=True):
        """
        Load a checkpoint into this solver.

        Args:
            ckpt_path (str): Path to the .pt file you saved.
            load_optimizer (bool): If True, restores optimizer state as well. 
            Use True to keep fitting, False otherwise.
        """
        ckpt = torch.load(ckpt_path, map_location=self.device)
        self.z = ckpt['z'].to(self.device)
        self.mapping_net.load_state_dict(ckpt['mapping_net'])
        self.image_net  .load_state_dict(ckpt['image_net'])

        if load_optimizer:
            self.optimizer.load_state_dict(ckpt['optimizer'])
            for state in self.optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(self.device)
        print(f"Loaded checkpoint from step {ckpt['step']}, loss {ckpt['loss']:.6f}")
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
        # caller supplied their own solver: return only the metrics/recon
        return out


    
    



