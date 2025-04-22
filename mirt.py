
# This file contains code adopted and modified from:
# Source: https://github.com/jaejun-yoo/TDDIP/
# Original file: models/basicnet.py
# License: Creative Commons BY-NC 4.0 License 

import os
import yaml
import importlib
from tomosipo_dynamic.torch_support import AutogradDynamicOperator
from tomosipo_dynamic.utils import move_time_to_first, to_numpy
from types import SimpleNamespace
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

class Solver:
    def __init__(self, A, y, model_module, opt):
        self.A = A                  # tomosipo_dynamic.DynamicOperator
        self.A = AutogradDynamicOperator(dynamic_operator=A, num_extra_dims=1)
        self.y = move_time_to_first(y)
        self.opt = opt

        self.K = A.num_bins     
        self.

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
    

def load_config(path):
    with open(path, 'r') as f:
        config_dict = yaml.safe_load(f)
    return SimpleNamespace(**config_dict)


def mirt(A, y, config_path, x_gt=None, solver=None):
    opt = load_config(config_path)

    new_solver = solver is None
    if new_solver:
        solver = Solver(A, y, opt)

    if not opt.istest:
        solver.fit()

    out = solver.evaluate(x_gt=x_gt)

    if new_solver:
        return out, solver
    else:
        # caller supplied their own solver: return only the metrics/recon
        return out


    
    



