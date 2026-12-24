"""A motion model for SAMCIRT backed by the ImWIP warping library.

It is not part of tsd_algorithms. It has the same members as the
grid translation of motion_grid.py, so mirt() runs with either one unchanged

    motion = ImWIPMotion(warp_fn, vol_shape)
    recon, opt_vars, solver = mirt(A, y, config=config, motion=motion)

warp_fn(p_t) builds the ImWIP warping operator of one frame from its motion
parameters, for example

    def warp_fn(p_t):
        return imwip.AffineWarpingOperator3D(im_shape=vol_shape, translation=tuple(p_t),
                                             adjoint_type="inverse", indexing="ij",
                                             backend="cpp")

On several GPUs the workers receive the motion model pickled, so warp_fn must
be a module level function, not a lambda or a nested function.

ImWIP works on the host, so every call copies between the device and the host.
"""

import imwip
import numpy as np
import torch


def _host(x):
    return x.detach().cpu().numpy().astype(np.float32).ravel()


class ImWIPMotion:
    """M_t(p_t) as the ImWIP operator warp_fn(p_t). dof names the degrees of
    freedom p_t holds, as imwip.diff expects them, and n_params is their number
    per frame, by default one translation per axis longer than one voxel."""

    def __init__(self, warp_fn, vol_shape, dof=("trans",), n_params=None):
        self.warp_fn = warp_fn
        self.vol_shape = tuple(vol_shape)
        self.dof = list(dof)
        self.n_params = n_params if n_params is not None else sum(s > 1 for s in self.vol_shape)

    def forward(self, x_0, p_t):
        x_t = self.warp_fn(_host(p_t)) @ _host(x_0)
        return torch.from_numpy(np.asarray(x_t, dtype=np.float32)).view(self.vol_shape).to(x_0.device)

    def adjoint(self, grad, p_t):
        g = self.warp_fn(_host(p_t)).T @ _host(grad)
        return torch.from_numpy(np.asarray(g, dtype=np.float32)).view(self.vol_shape).to(grad.device)

    def param_grad(self, grad, x_0, p_t, x_t):
        dMx = imwip.diff(self.warp_fn(_host(p_t)), _host(x_0), to=self.dof)[0]
        g_p = dMx.T @ _host(grad)
        return torch.from_numpy(np.asarray(g_p, dtype=np.float32)).to(grad.device)
