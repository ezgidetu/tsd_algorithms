"""The two networks of TD-DIP for 3D frames.

The architecture follows the 2D networks of Yoo et al., "Time-dependent deep
image prior for dynamic MRI", https://github.com/jaejun-yoo/TDDIP
(models/basicnet2.py), without the normalization layers. Their code is
licensed under Creative Commons BY-NC 4.0,
https://creativecommons.org/licenses/by-nc/4.0/.
"""

import math

import torch.nn as nn


class MappingNet3D(nn.Sequential):
    """Maps a latent code z_t to the style volume, flattened to style_size^3 values."""

    def __init__(self, config):
        widths = [config.latent_dim] + [config.hidden_dim] * (config.depth + 1)
        layers = []
        for n_in, n_out in zip(widths, widths[1:]):
            layers += [nn.Linear(n_in, n_out), nn.LeakyReLU(inplace=True)]
        super().__init__(*layers, nn.Linear(config.hidden_dim, config.style_size ** 3))


class Net3D(nn.Module):
    """Decodes the style volume into a frame. Every stage applies Nr + 1
    convolutions and every stage after the first doubles the resolution, until
    the volume has grown by up_factor. The center of size target_shape is the
    frame."""

    def __init__(self, config):
        super().__init__()
        n_doublings = round(math.log2(config.up_factor))
        if 2 ** n_doublings != config.up_factor:
            raise ValueError(f"up_factor must be a power of 2, got {config.up_factor}.")

        def conv(n_in, n_out):
            return nn.Conv3d(n_in, n_out, 3, padding=1, bias=config.need_bias)

        layers = []
        channels = config.input_nch
        for stage in range(n_doublings + 1):
            if stage > 0:
                layers.append(nn.Upsample(scale_factor=2, mode=config.upsample_mode))
            for _ in range(config.Nr + 1):
                layers += [conv(channels, config.ndf), nn.LeakyReLU(inplace=True)]
                channels = config.ndf
        layers.append(conv(channels, config.output_nch))

        self.layers = nn.Sequential(*layers)
        self.target_shape = tuple(config.target_shape)

    def forward(self, style):
        x = self.layers(style)
        start = [(n - m) // 2 for n, m in zip(x.shape[2:], self.target_shape)]
        return x[(...,) + tuple(slice(s, s + m) for s, m in zip(start, self.target_shape))]
