import importlib
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from types import SimpleNamespace
from tsd_algorithms.algo import TSDAlgorithm 

def load_config(path): # TODO: will go to utils.py
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return SimpleNamespace(**cfg)

def tddip(A, y, config_path=None, config=None, x_gt=None, solver=None):
    """Implements time-dependent deep image prior using: Yoo et al., 2021 (TD-DIP for dynamic MRI).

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
    if config is None:  
        config = load_config(config_path)

    torch.manual_seed(config.seed)
    if not hasattr(config, "device"):
        config.device = y.device if y.is_cuda else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    
    model = importlib.import_module(f"tsd_algorithms.models.{config.model.lower()}")

    new_solver = solver is None
    if new_solver:
        solver = TDDIPAlgorithm(A, y, model, config)

    if not getattr(config, "istest", False):
        recon = solver.run(config.n_iter)
        return (recon, solver) if new_solver else recon

    out = solver.evaluate(x_gt)
    return (recon, out, solver) if new_solver else recon, out

class TDDIPAlgorithm(TSDAlgorithm):
    def __init__(self, A, y, model, config):
        self.config = config
        self.latent_dim = config.latent_dim
        
        self.device = torch.device(config.device)
        # TODO: implement a function to select latent space given the type of the manifold (line, circle, helix) 
        # Designing the latent space self.z:
        
        z_start = torch.randn(self.latent_dim, device=self.device)

        if A.num_bins > 1:
            z_end = torch.randn(self.latent_dim, device=self.device)
            self.z = torch.stack([
                z_start + (z_end - z_start) * (t / (A.num_bins - 1))
                for t in range(A.num_bins)
            ], dim=0)
        else:
            self.z = z_start.unsqueeze(0)
        
        '''
        self.z = torch.stack([
            torch.randn(self.latent_dim, device=config.device)
            for t in range(A.num_bins)
        ], dim=0)
        idx = torch.randperm(self.z.size(0))
        self.z = self.z[idx]
        '''

        '''
        self.z = torch.stack([
            z_start 
            for t in range(A.num_bins)
        ], dim=0)        
        '''
        if self.config.ndim == 2:
            self.mapping_net = model.MappingNet(config).to(self.device)
            self.image_net   = model.Net(config).to(self.device)        
        else:
            self.mapping_net = model.MappingNet3D(config).to(self.device)
            self.image_net   = model.Net3D(config).to(self.device)      


        # sanity check:
        print("mapping_net device:", next(self.mapping_net.parameters()).device)
        print("image_net device:",   next(self.image_net.parameters()).device)
        print("z device:", self.z.device)
        
        optimizer = optim.Adam(
            list(self.mapping_net.parameters()) + list(self.image_net.parameters()),
            lr=config.lr,
        )
        data_loss = nn.MSELoss()
        super().__init__(
            A, 
            y, 
            data_loss=data_loss,
            optimizer=optimizer,  
            config=config
        )

    # Overriding base class methods:
    def generate_xt(self, t, requires_grad=False):
        z_t = self.z[t]  
        style_vec = self.mapping_net(z_t)  # shape: [style_dim]
        S = self.config.style_size
        if self.config.ndim == 2:           
            style = style_vec.view(1, 1, S, S)
        elif self.config.ndim == 3:
            style = style_vec.view(1, 1, S, S, S)
        else:
            raise ValueError(f"Unsupported ndim={self.config.ndim}; expected 2 or 3.")

        x_t = self.image_net(style).squeeze(0)        
        if requires_grad:
            x_t.requires_grad_(True)
        else:
            x_t = x_t.detach()

        return x_t.squeeze(0) if self.config.ndim == 3 else x_t

    def backward_downstream_grad(self, x_t, grad_x_t, t):
        """Use autograd to propagate gradients through the networks."""
        x_t.backward(grad_x_t, retain_graph=False)

    def set_eval_mode(self):
        self.mapping_net.eval()
        self.image_net.eval()


