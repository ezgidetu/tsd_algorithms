import importlib
from types import SimpleNamespace

import torch
import yaml

from tsd_algorithms.algo import TSDAlgorithm
from tsd_algorithms.optim import AdamOptimizer


def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return SimpleNamespace(**cfg)


def tddip(A, y, config_path=None, config=None, x_gt=None, solver=None):
    if config is None:
        config = load_config(config_path)

    torch.manual_seed(config.seed)
    if not hasattr(config, "device"):
        config.device = y.device if isinstance(y, torch.Tensor) and y.is_cuda else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    model = importlib.import_module(f"tsd_algorithms.models.{config.model.lower()}")

    new_solver = solver is None
    if new_solver:
        solver = TDDIPAlgorithm(A, y, model, config)

    if not getattr(config, "istest", False):
        recon = solver.run(config.n_iter)
        return (recon, solver) if new_solver else recon

    recon, metrics = solver.evaluate(x_gt)
    return (recon, metrics, solver) if new_solver else (recon, metrics)


class TDDIPAlgorithm(TSDAlgorithm):
    """Time dependent deep image prior. Frame t is x_t = G_W(z_t), one decoder
    whose weights W are the time invariant parameters θ, applied to a latent
    code z_t per frame. The latents are fixed, so there are no per frame
    parameters, and there is no hidden state."""

    def __init__(self, A, y, model, config):
        if config.ndim not in (2, 3):
            raise ValueError(f"Unsupported ndim={config.ndim}, expected 2 or 3.")
        self.config = config
        self.latent_dim = config.latent_dim
        self.device = torch.device(config.device)

        # The latents lie on a straight line between two random endpoints.
        z_start = torch.randn(self.latent_dim, device=self.device)
        if A.num_bins > 1:
            z_end = torch.randn(self.latent_dim, device=self.device)
            self.z = torch.stack([
                z_start + (z_end - z_start) * (t / (A.num_bins - 1))
                for t in range(A.num_bins)
            ], dim=0)
        else:
            self.z = z_start.unsqueeze(0)

        # G_W is a mapping network from z_t to a style volume, followed by a
        # convolutional decoder.
        if config.ndim == 2:
            self.mapping_net = model.MappingNet(config).to(self.device)
            self.image_net   = model.Net(config).to(self.device)
        else:
            self.mapping_net = model.MappingNet3D(config).to(self.device)
            self.image_net   = model.Net3D(config).to(self.device)

        net_params = list(self.mapping_net.parameters()) + list(self.image_net.parameters())
        optimizer = AdamOptimizer(net_params, torch.optim.Adam(net_params, lr=config.lr))

        super().__init__(
            A, y, optimizer=optimizer, config=config,
            image_space_regularizer=[p for p in (getattr(config, "spatial_regularizer", None),
                                           getattr(config, "temporal_regularizer", None))
                               if p is not None],
            variant_regularizer=getattr(config, "variant_regularizer", None),
            invariant_regularizer=getattr(config, "invariant_regularizer", None),
        )

    def prior_map(self, t, state=None, requires_grad=False):
        S = self.config.style_size
        style = self.mapping_net(self.z[t]).view(1, 1, *[S] * self.config.ndim)

        x_t = self.image_net(style).squeeze(0)
        if requires_grad:
            x_t.requires_grad_(True)
        else:
            x_t = x_t.detach()

        x_t = x_t.squeeze(0) if self.config.ndim == 3 else x_t   # drop the channel axis
        return x_t, None

    def downstream_grads(self, x_t, grad_x_t, t):
        x_t.backward(grad_x_t)

    def set_eval_mode(self):
        self.mapping_net.eval()
        self.image_net.eval()

    def set_train_mode(self):
        self.mapping_net.train()
        self.image_net.train()
