import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from IPython.display import HTML
import imageio

def overlay_frames(x, recon, scale=None, interval=200, cmap=None):
    """
    Create an overlay animation comparing ground truth and reconstruction frames.

    Args:
        x: Ground truth array of shape (..., H, W, K_gt)
        recon: Reconstruction array of shape (1, C, H, W, K_rec) or (H, W, K_rec)
        scale: int, factor by which ground truth frames exceed recon frames in time dimension.
               If None, computed as x.shape[-1] // recon.shape[-1].
        interval: ms between frames
        cmap: Not used. Included for signature compatibility.

    Returns:
        IPython.display.HTML object containing the animation.
    """
    # Normalize function
    def normalize(img):
        img = img.astype(np.float32)
        return (img - img.min()) / (img.max() - img.min() + 1e-8)

    # Determine scale
    K_rec = recon.shape[-1]
    if scale is None:
        K_gt = x.shape[-1]
        scale = K_gt // K_rec

    # Extract frames
    # recon: (1,C,H,W,K_rec) or (H,W,K_rec)
    if recon.ndim == 5:
        # remove batch and channel dims
        recon_frames = [recon[0, 0, ..., t] for t in range(K_rec)]
    elif recon.ndim == 4:
        # single-channel, no batch dim: (C, H, W, K)
        recon_frames = [recon[0, ..., t] for t in range(K_rec)]
    elif recon.ndim == 3:
        # no channel, no batch: (H, W, K)
        recon_frames = [recon[..., t] for t in range(K_rec)]
    else:
        raise ValueError(f"Unsupported recon shape: {recon.shape}")

    # Extract ground truth frames
    truth_frames = [x[..., t * scale] for t in range(K_rec)]

    # Build overlay frames (red=recon, green=gt)
    H, W = recon_frames[0].shape
    overlay_frames = []
    for gt_img, rec_img in zip(truth_frames, recon_frames):
        gt_n = normalize(gt_img)
        rec_n = normalize(rec_img)
        rgb = np.zeros((H, W, 3), dtype=np.float32)
        rgb[..., 0] = rec_n  # red channel
        rgb[..., 1] = gt_n   # green channel
        overlay_frames.append(rgb)

    # Create animation
    fig, ax = plt.subplots(figsize=(5,5))
    im = ax.imshow(overlay_frames[0])
    ax.axis('off')

    def update(t):
        im.set_array(overlay_frames[t])
        ax.set_title(f"Overlay Frame {t} (GT=green, Recon=red)")
        return [im]

    ani = animation.FuncAnimation(
        fig, update,
        frames=K_rec,
        interval=interval,
        blit=True
    )
    plt.close(fig)
    return HTML(ani.to_jshtml())


def save_gif(recon, filename, fps=5, loop=0):
    duration = 1.0 / fps
    writer = imageio.get_writer(filename, mode='I', duration=duration, loop=loop)

    for frame in recon:
        if frame.ndim == 2:
            img = np.clip(frame, 0, 1)
            img = (img * 255).astype(np.uint8)
            rgb = np.stack([img, img, img], axis=-1)

        elif frame.ndim == 3:
            img = frame
            if img.dtype != np.uint8:
                img = np.clip(img, 0, 1)
                rgb = (img * 255).astype(np.uint8)
            else:
                rgb = img

        else:
            raise ValueError(f"save_gif: each frame must be 2D or 3D, got shape {frame.shape}")

        writer.append_data(rgb)

    writer.close()
