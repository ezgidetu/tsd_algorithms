"""A motion model for SAMCIRT that translates the volume on the voxel grid.

It is not part of tsd_algorithms. It provides the members mirt() expects of a motion model

    motion = TranslationMotionOperator(vol_shape)
    recon, opt_vars, solver = mirt(A, y, config=config, motion=motion)

motion_imwip.py next to it provides the same members for a warp of the external ImWIP library.
"""

import torch
import torch.nn.functional as F


def _norm_shift(shift_voxels, size):
    return 2.0 * shift_voxels / max(size - 1, 1)


_GRID_CACHE = {}


def _make_grid(params_t, vol_shape, device, dtype):
    if len(vol_shape) == 3:
        D, H, W = vol_shape
        tz, ty, tx = params_t.float()
        key = (str(device), vol_shape, dtype)
        if key not in _GRID_CACHE:
            _GRID_CACHE[key] = torch.empty(1, D, H, W, 3, device=device, dtype=dtype)
        grid = _GRID_CACHE[key]
        grid[0, :, :, :, 0] = (torch.linspace(-1, 1, W, device=device, dtype=dtype) + _norm_shift(tx, W)).view(1, 1, W)
        grid[0, :, :, :, 1] = (torch.linspace(-1, 1, H, device=device, dtype=dtype) + _norm_shift(ty, H)).view(1, H, 1)
        grid[0, :, :, :, 2] = (torch.linspace(-1, 1, D, device=device, dtype=dtype) + _norm_shift(tz, D)).view(D, 1, 1)
        return grid

    H, W = vol_shape
    ty, tx = params_t.float()
    shift = torch.stack([_norm_shift(tx, W), _norm_shift(ty, H)])
    theta = torch.cat([torch.eye(2, device=device, dtype=dtype), shift.view(2, 1)], dim=1)
    return F.affine_grid(theta.unsqueeze(0), (1, 1, H, W), align_corners=True)


def _apply_grid_sample(x, params_t, vol_shape):
    grid = _make_grid(params_t, vol_shape, x.device, x.dtype)
    return F.grid_sample(
        x.view(1, 1, *vol_shape), grid,
        mode="bilinear", padding_mode="zeros", align_corners=True,
    ).squeeze()


def _spatial_diff(x_t, dim):
    ndim = x_t.dim()
    pad = [0] * (2 * ndim)
    idx = 2 * (ndim - 1 - dim)
    pad[idx] = pad[idx + 1] = 1
    x_pad = F.pad(x_t, pad)
    return (torch.narrow(x_pad, dim, 2, x_t.size(dim)) - torch.narrow(x_pad, dim, 0, x_t.size(dim))) / 2.0


class TranslationMotionOperator:
    """A translation of the volume by p_t voxels along each axis.

    The warp and both gradients are computed directly instead of through
    autograd, which would keep the sampling grid of every frame, about 1.41 GB
    at 512³.
    """

    def __init__(self, vol_shape):
        if len(vol_shape) not in (2, 3):
            raise ValueError(f"vol_shape must be 2-D or 3-D, got {vol_shape}")
        self.vol_shape = vol_shape
        self.n_params = len(vol_shape)

    def forward(self, x, params_t):
        return _apply_grid_sample(x, params_t, self.vol_shape)

    def adjoint(self, grad, params_t):
        # The adjoint of a translation is the translation back.
        return _apply_grid_sample(grad, -params_t, self.vol_shape)

    def param_grad(self, grad, x_0, p_t, x_t):
        # x_t(r) = x_0(r + p_t), so the derivative for p_t along axis i is the
        # derivative of x_t along that axis, summed against grad.
        return torch.stack([
            (grad * _spatial_diff(x_t, i)).sum()
            for i in range(len(self.vol_shape))
        ])
