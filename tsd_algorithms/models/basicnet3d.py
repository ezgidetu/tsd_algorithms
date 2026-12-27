import math
import numpy as np
import torch
import torch.nn as nn

# This code is adapted from:
# Source: https://github.com/jaejun-yoo/TDDIP/
# Original file: models/basicnet2.py
# License: Creative Commons BY-NC 4.0 License
# https://creativecommons.org/licenses/by-nc/4.0/
# Changes: 3D convolutions and upsampling, a separate upsampling factor per axis,
# no normalization layers, and a center crop to target_shape.


# ---------- small utils ----------

def conv3d(in_ch, out_ch, k, bias=True):
    """3D conv with 'same' padding for odd kernels."""
    pad = k // 2
    return nn.Conv3d(in_ch, out_ch, k, padding=pad, bias=bias)

def _upschedule(up_factor):
    """
    Turn up_factor into a per-stage schedule of 3D scale_factors.
    Accepts:
      - int power-of-two (e.g., 8 -> [(2,2,2)]*3)
      - tuple of ints, each power-of-two, e.g. (4,2,1) -> [(2,2,1), (2,1,1)]
    """
    if isinstance(up_factor, int):
        k = int(round(math.log2(up_factor)))
        if 2**k != up_factor:
            raise ValueError("up_factor must be a power of 2 for 3D int form.")
        return [(2, 2, 2)] * k

    if isinstance(up_factor, (tuple, list)) and len(up_factor) == 3:
        kx = int(round(math.log2(up_factor[0]))) if up_factor[0] > 0 else 0
        ky = int(round(math.log2(up_factor[1]))) if up_factor[1] > 0 else 0
        kz = int(round(math.log2(up_factor[2]))) if up_factor[2] > 0 else 0
        if 2**kx != up_factor[0] or 2**ky != up_factor[1] or 2**kz != up_factor[2]:
            raise ValueError("Each up_factor component must be a power of 2, e.g. (4,2,1).")

        # build per-stage (sx,sy,sz) with at most 1 step per dim each stage
        stages = []
        for _ in range(max(kx, ky, kz)):
            sx = 2 if _ < kx else 1
            sy = 2 if _ < ky else 1
            sz = 2 if _ < kz else 1
            stages.append((sx, sy, sz))
        return stages

    raise TypeError("up_factor must be int or (int,int,int).")

  

# ---------- mapping network (unchanged math, 3D-aware style size) ----------

class MappingNet3D(nn.Module):
    """
    If your style is a per-voxel 3D modulation of size (S,S,S),
    then style_dim = S^3. If instead you want a channel-wise style,
    keep style_dim = C and modulate channels, not voxels.
    """
    def __init__(self, opt):
        super().__init__()
        latent_dim = opt.latent_dim
        # NOTE: was style_size**2 for 2D; make it cubic for 3D volumes.
        style_dim  = int(opt.style_size) ** 3
        hidden_dim = opt.hidden_dim
        depth      = opt.depth

        layers = [nn.Linear(latent_dim, hidden_dim), nn.LeakyReLU(inplace=True)]
        for _ in range(depth):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.LeakyReLU(inplace=True)]
        layers += [nn.Linear(hidden_dim, style_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)

# ---------- Central crop as a layer of network ----------
class CenterCrop3D(nn.Module):
    def __init__(self, target_shape):
        """
        target_shape: tuple or list of (D, H, W)
        """
        super().__init__()    
        self.target_shape = target_shape
    
    def forward(self, x):
        # x: (B, C, D, H, W)
        B, C, D, H, W = x.shape
        td, th, tw = self.target_shape

        sd = (D - td) // 2
        sh = (H - th) // 2
        sw = (W - tw) // 2

        return x[:, :, sd:sd+td, sh:sh+th, sw:sw+tw]
    

# ---------- main 3D UNet-ish tower ----------

class Net3D(nn.Module):
    def __init__(self, opt):
        """Nr
        Expects opt to provide:
          - input_nch, output_nch
          - ndf (base channels), Nr (repeats per scale), need_bias
          - up_factor: int or (fx,fy,fz), powers-of-two
          - upsample_mode: 'trilinear' (recommended) or 'nearest'
          - norm: 'instance' (default) or 'group'
        """
        super().__init__()
        inp_ch  = int(opt.input_nch)
        out_ch  = int(opt.output_nch)
        ndf     = int(opt.ndf)
        Nr      = int(opt.Nr)
        need_bias    = bool(opt.need_bias)
        upsample_mode = getattr(opt, "upsample_mode", "trilinear")
        norm_type     = getattr(opt, "norm", "instance")

        if upsample_mode not in ("trilinear", "nearest"):
            raise ValueError("upsample_mode should be 'trilinear' or 'nearest' for 3D")

        Norm = (lambda c: nn.InstanceNorm3d(c, affine=False)) if norm_type == "instance" \
               else (lambda c: nn.GroupNorm(num_groups=min(8, c), num_channels=c))

        # initial block
        layers = [
            conv3d(inp_ch, ndf, 3, bias=need_bias),
            #Norm(ndf),
            nn.LeakyReLU(inplace=True),
        ]

        # residual-ish stack at base res
        for _ in range(Nr):
            layers += [
                conv3d(ndf, ndf, 3, bias=need_bias),
                #Norm(ndf),
                nn.LeakyReLU(inplace=True),
            ]

        # upsampling schedule
        stages = _upschedule(getattr(opt, "up_factor", 1))
        for scale in stages:
            layers += [
                nn.Upsample(scale_factor=scale, mode=upsample_mode, align_corners=False) \
                    if upsample_mode == "trilinear" else \
                nn.Upsample(scale_factor=scale, mode=upsample_mode),
                conv3d(ndf, ndf, 3, bias=need_bias),
                #Norm(ndf),
                nn.LeakyReLU(inplace=True),
            ]
            for _ in range(Nr):
                layers += [
                    conv3d(ndf, ndf, 3, bias=need_bias),
                    #Norm(ndf),
                    nn.LeakyReLU(inplace=True),
                ]

        # final conv
        layers += [conv3d(ndf, out_ch, 3, bias=need_bias)]

        self.net = nn.Sequential(*layers)
        self.crop = CenterCrop3D(target_shape=tuple(opt.target_shape))
    def forward(self, z, s=None):
        """
        z: (B, C, D, H, W)
        s: optional style input (unused here; wire it in if you modulate).
        """
        x = self.net(z)
        x_cropped = self.crop(x)  
        return x_cropped
