"""
Model loading utilities for TSD algorithms.

Encapsulates architecture-specific dependencies (e.g., guided_diffusion)
so that algorithm code only sees a callable model with forward(x, t).
"""

import torch
from .guided_diffusion.script_util import create_model


def load_diffusion_model(model_cfg, data_cfg, device):
    """
    Load a diffusion model from config and checkpoint.

    Args:
        model_cfg: SimpleNamespace with model architecture + ckpt_load_name
        data_cfg: SimpleNamespace with channels, etc.
        device: torch.device

    Returns:
        nn.Module on device, in eval mode
    """
    model = create_model(
        image_size=getattr(model_cfg, 'image_size', 120),
        num_channels=getattr(model_cfg, 'num_channels', 128),
        num_res_blocks=getattr(model_cfg, 'num_res_blocks', 2),
        channel_mult=getattr(model_cfg, 'channel_mult', "1,1,2,3"),
        learn_sigma=getattr(model_cfg, 'learn_sigma', True),
        class_cond=False,
        attention_resolutions=getattr(model_cfg, 'attention_resolutions', "30,15"),
        num_heads=4,
        num_head_channels=64,
        num_heads_upsample=-1,
        use_scale_shift_norm=getattr(model_cfg, 'use_scale_shift_norm', True),
        use_fp16=getattr(model_cfg, 'use_fp16', False),
        resblock_updown=getattr(model_cfg, 'resblock_updown', True),
        dropout=getattr(model_cfg, 'dropout', 0.1),
        use_new_attention_order=False,
        in_channels=getattr(data_cfg, 'channels', 1),
    )

    ckpt = torch.load(model_cfg.ckpt_load_name, map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    else:
        state_dict = ckpt

    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    use_fp16 = getattr(model_cfg, 'use_fp16', False)
    if not use_fp16:
        # Upcast to float32 so weights and activations are consistent.
        state_dict = {k: v.float() if v.is_floating_point() else v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    if use_fp16:
        # convert_to_fp16() converts ALL torso weights AND biases to fp16 together,
        # which avoids the "Input type (Half) and bias type (float)" mismatch that
        # occurs when activations are cast to fp16 but biases are still float32.
        model.convert_to_fp16()
    model.eval().to(device)
    return model
