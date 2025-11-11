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

def tddip(A, y, config_path, x_gt=None, solver=None):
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
    opt = load_config(config_path)
    torch.manual_seed(opt.seed)
    opt.device = y.device if y.is_cuda else f"cuda:{opt.gpu_num}" if torch.cuda.is_available() else "cpu"
    
    model = importlib.import_module(f"tsd_algorithms.models.{opt.model.lower()}")

    new_solver = solver is None
    if new_solver:
        solver = TDDIPAlgorithm(A, y, model, opt)

    if not opt.istest:
        solver.fit(opt.n_iter)

    out = solver.evaluate(x_gt)
    return (out, solver) if new_solver else out

class TDDIPAlgorithm(TSDAlgorithm):
    def __init__(self, A, y, model, config):
        self.latent_dim = config.latent_dim

        # TODO: implement a function to select latent space given the type of the manifold (line, circle, helix) 
        # Designing the latent space self.z:
        
        z_start = torch.randn(self.latent_dim, device=config.device)
        z_end = torch.randn(self.latent_dim, device=config.device)
        self.z = torch.stack([
            z_start + (z_end - z_start) * (t / (A.num_bins - 1))
            for t in range(A.num_bins)
        ], dim=0)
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

        self.mapping_net = model.MappingNet(config).to(config.device)
        self.image_net = model.Net(config).to(config.device)

        optimizer = optim.Adam(
            list(self.mapping_net.parameters()) + list(self.image_net.parameters()),
            lr=config.lr,
        )
        loss_fn = nn.MSELoss()
        super().__init__(A, y, optimizer, loss_fn, config)

    # Overriding base class methods:
    def generate_xt(self, t, requires_grad: bool = False):
        z_t = self.z[t]
        style = self.mapping_net(z_t).view(1, 1, self.config.style_size, self.config.style_size)
        x_t = self.image_net(style).squeeze(0)
        if requires_grad:
            x_t.requires_grad_(True) # for fitting
        return x_t # for evaluating

    #def backward_downstream_grad(self, x_t, grad_x_t, t):
    #    x_t.backward(grad_x_t, retain_graph=True) # 

    def set_eval_mode(self):
        self.mapping_net.eval()
        self.image_net.eval()
