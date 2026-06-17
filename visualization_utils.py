import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from IPython.display import HTML, Image, display
import imageio
#TODO:  a stale pip mkl-fft 2.1.2 remains in the env (inert with PyPI numpy, but worth removing next time you touch the env). Also noted in memory that visualization_utils.py is temporary and slated for removal whenever you say so.
def center_slices_montage(
    vol3d,
    title=None,
    save_path=None,
    cmap="gray",
    vmin=None,
    vmax=None,
    slice_titles=True,
    wspace=0.02,
    pad_inches=0.02,
):
    """Show/save 3 orthogonal central slices from (Nz, Ny, Nx) volume."""
    assert vol3d.ndim == 3, "Expected (Nz, Ny, Nx)"
    Nz, Ny, Nx = vol3d.shape
    cz, cy, cx = Nz // 2, Ny // 2, Nx // 2

    fig, axs = plt.subplots(1, 3, figsize=(9, 3), gridspec_kw={"wspace": wspace})
    
    axs[0].imshow(vol3d[cz, :, :], origin="upper", cmap=cmap, vmin=vmin, vmax=vmax)
    if slice_titles:
        axs[0].set_title("Z-center (XY plane)")
    
    axs[1].imshow(vol3d[:, cy, :], origin="upper", cmap=cmap, vmin=vmin, vmax=vmax)
    if slice_titles:
        axs[1].set_title("Y-center (XZ plane)")
    
    axs[2].imshow(vol3d[:, :, cx], origin="upper", cmap=cmap, vmin=vmin, vmax=vmax)
    if slice_titles:
        axs[2].set_title("X-center (YZ plane)")
    
    for ax in axs:
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=12)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.9 if title else 1, wspace=wspace)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", pad_inches=pad_inches)
        plt.close(fig)
    else:
        plt.show()

def mip_montage(vol3d, title=None, save_path=None, cmap="gray"):
    """Show/save 3 orthogonal Maximum Intensity Projections from (Nz, Ny, Nx) volume.

    vol3d: 3D numpy array, shape (Nz, Ny, Nx)
    """
    assert vol3d.ndim == 3, "Expected (Nz, Ny, Nx)"
    Nz, Ny, Nx = vol3d.shape

    # MIPs along each axis:
    # - MIPz: collapse over z -> XY image
    # - MIPy: collapse over y -> XZ image
    # - MIPx: collapse over x -> YZ image
    mip_z = vol3d.max(axis=0)  # (Ny, Nx)
    mip_y = vol3d.max(axis=1)  # (Nz, Nx)
    mip_x = vol3d.max(axis=2)  # (Nz, Ny)

    fig, axs = plt.subplots(1, 3, figsize=(12, 4))

    axs[0].imshow(mip_z, origin="upper", cmap=cmap)
    axs[0].set_title("MIP over Z (XY)")

    axs[1].imshow(mip_y, origin="upper", cmap=cmap)
    axs[1].set_title("MIP over Y (XZ)")

    axs[2].imshow(mip_x, origin="upper", cmap=cmap)
    axs[2].set_title("MIP over X (YZ)")

    for ax in axs:
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def animate_volume(volume, axis='z', index=None, cmap='viridis', interval=200, save_path=None, fps=5):
    axis = axis.lower()
    assert axis in ('z', 'y', 'x'), "Axis must be 'z', 'y', or 'x'"
    axis_map = {'z': 1, 'y': 2, 'x': 3}
    ax_idx = axis_map[axis]
    index = index if index is not None else volume.shape[ax_idx] // 2

    def get_slice(frame):
        if axis == 'z':
            return volume[frame, index, :, :]
        elif axis == 'y':
            return volume[frame, :, index, :]
        elif axis == 'x':
            return volume[frame, :, :, index]

    fig, ax = plt.subplots()
    slice_0 = get_slice(0)
    im = ax.imshow(slice_0, cmap=cmap, vmin=volume.min(), vmax=volume.max())
    ax.set_title(f"Frame 0 @ {axis}={index}")
    ax.axis("off")

    def update(frame):
        im.set_data(get_slice(frame))
        ax.set_title(f"Frame {frame} @ {axis}={index}")
        return [im]

    ani = animation.FuncAnimation(fig, update, frames=volume.shape[0], interval=interval, blit=True)
    if save_path:
        ani.save(save_path, writer='ffmpeg', fps=fps)
        print(f"Saved animation to {save_path}")
    else:
        from IPython.display import HTML
        plt.close()
        return HTML(ani.to_jshtml())

def animate_mip(volume, axis='z', cmap='viridis', interval=200, save_path=None, fps=5):
    axis = axis.lower()
    assert axis in ('z', 'y', 'x'), "Axis must be 'z', 'y', or 'x'"
    
    # Check if it's a torch tensor
    is_torch = hasattr(volume, 'dim')

    def get_mip(frame):
        vol_frame = volume[frame]  # (Nz, Ny, Nx)
        
        if is_torch:
            # PyTorch: use dim and extract [0] for values
            if axis == 'z':
                mip = vol_frame.max(dim=0)[0]
            elif axis == 'y':
                mip = vol_frame.max(dim=1)[0]
            elif axis == 'x':
                mip = vol_frame.max(dim=2)[0]
            return mip.cpu().numpy()
        else:
            # NumPy: use axis directly
            if axis == 'z':
                mip = vol_frame.max(axis=0)
            elif axis == 'y':
                mip = vol_frame.max(axis=1)
            elif axis == 'x':
                mip = vol_frame.max(axis=2)
            return mip

    # Get min/max for colormap scaling
    if is_torch:
        vmin, vmax = volume.min().item(), volume.max().item()
    else:
        vmin, vmax = volume.min(), volume.max()

    fig, ax = plt.subplots()
    mip_0 = get_mip(0)
    im = ax.imshow(mip_0, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(f"Frame 0 MIP over {axis.upper()}")
    ax.axis("off")

    def update(frame):
        im.set_data(get_mip(frame))
        ax.set_title(f"Frame {frame} MIP over {axis.upper()}")
        return [im]

    ani = animation.FuncAnimation(fig, update, frames=volume.shape[0], interval=interval, blit=True)
    if save_path:
        ani.save(save_path, writer='ffmpeg', fps=fps)
        print(f"Saved MIP animation to {save_path}")
    else:
        from IPython.display import HTML
        plt.close()
        return HTML(ani.to_jshtml())


def show_montage(volume, axis='z', indices=None, frame_indices=None, cmap='viridis'):
    """
    Show a montage of slices from a 4D volume (t, z, y, x) along a specified axis and selected frames.
    """
    axis = axis.lower()
    assert axis in ('z', 'y', 'x'), "Axis must be 'z', 'y', or 'x'"
    axis_map = {'z': 1, 'y': 2, 'x': 3}
    ax_idx = axis_map[axis]

    indices = indices or [volume.shape[ax_idx] // 2]
    frame_indices = frame_indices or [0]

    fig, axes = plt.subplots(len(indices), len(frame_indices), figsize=(3 * len(frame_indices), 3 * len(indices)))

    if len(indices) == 1:
        axes = axes[np.newaxis, :]
    
    if len(frame_indices) == 1:
        axes = axes[:, np.newaxis]

    for i, idx in enumerate(indices):
        for j, t in enumerate(frame_indices):
            ax = axes[i, j]
            if axis == 'z':
                img = volume[t, idx, :, :]
            elif axis == 'y':
                img = volume[t, :, idx, :]
            elif axis == 'x':
                img = volume[t, :, :, idx]
            ax.imshow(img, cmap=cmap)
            ax.set_title(f"Frame {t}, {axis.upper()}={idx}")
            ax.axis("off")

    plt.tight_layout()
    plt.show()

def extract_frames(arr):
    if arr.ndim == 5:
        return [arr[t, 0, 0, ...] for t in range(arr.shape[0])]
    elif arr.ndim == 4:
        return [arr[t, ...] for t in range(arr.shape[0])]
    elif arr.ndim == 3:
        return [arr[t, ...] for t in range(arr.shape[0])]
    else:
        raise ValueError(f"Unsupported shape: {arr.shape}")

    

####### OLD STAFF with OLD NOTATION! 

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from IPython.display import HTML

def overlay_frames(x, recon, interval=200, save_path=None, base_fps=5):
    def normalize(img):
        img = img.astype(np.float32)
        return (img - img.min()) / (img.max() - img.min() + 1e-8)

    # Extract frames
    recon_frames = extract_frames(recon)
    x_frames = extract_frames(x)

    K_rec = len(recon_frames)
    K_gt = len(x_frames)

    # Decide long vs short
    if K_gt >= K_rec:
        K_long, K_short = K_gt, K_rec
    else:
        K_long, K_short = K_rec, K_gt

    # Adjust FPS
    fps_long = base_fps
    fps_short = base_fps * (K_short / K_long)

    # Print FPS for clarity
    print(f"GT frames = {K_gt}, Recon frames = {K_rec}")
    print(f"FPS (long) = {fps_long:.2f}, FPS (short) = {fps_short:.2f}")

    # Resample frames so they match length
    if K_gt > K_rec:
        scale = K_gt // K_rec
        x_frames = [x_frames[t * scale] for t in range(K_rec)]
    elif K_rec > K_gt:
        scale = K_rec // K_gt
        recon_frames = [recon_frames[t * scale] for t in range(K_gt)]

    # Overlay images
    overlay_frames = []
    for gt_img, rec_img in zip(x_frames, recon_frames):
        gt_n = normalize(gt_img)
        rec_n = normalize(rec_img)
        H, W = gt_n.shape
        rgb = np.zeros((H, W, 3), dtype=np.float32)
        rgb[..., 0] = rec_n  # red = recon
        rgb[..., 1] = gt_n   # green = ground truth
        overlay_frames.append(rgb)

    # Animate
    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(overlay_frames[0])
    ax.axis('off')

    def update(t):
        im.set_array(overlay_frames[t])
        ax.set_title(f"Frame {t} (GT=green, Recon=red)")
        return [im]

    ani = animation.FuncAnimation(
        fig, update, frames=len(overlay_frames),
        interval=interval, blit=True
    )

    if save_path:
        writer = animation.FFMpegWriter(fps=fps_long)  # always use fps_long
        ani.save(save_path, writer=writer)
        plt.close(fig)
        print(f"Saved animation to {save_path}")
    else:
        plt.close(fig)
        return HTML(ani.to_jshtml())

def save_gif(recon, filename, fps=5, loop=0):
    recon = np.asarray(recon)
    if recon.ndim == 4 and recon.shape[0] == 1:
        recon = recon[0]
    duration = 1.0 / fps
    writer = imageio.get_writer(filename, mode='I', duration=duration, loop=loop)
    for i in range(recon.shape[-1]):
        frame = recon[..., i]
        writer.append_data(frame)
    writer.close()

def display_gif(recon, fps=5, loop=0):
    recon = np.asarray(recon)
    if recon.ndim == 4 and recon.shape[0] == 1:
        recon = recon[0]  # remove channel dimension

    # Normalize for visibility
    recon = recon - recon.min()
    recon = (255 * recon / (recon.max() + 1e-6)).astype(np.uint8)

    duration = 1.0 / fps
    with imageio.get_writer('/tmp/temp_recon.gif', mode='I', duration=duration, loop=loop) as writer:
        for i in range(recon.shape[-1]):
            writer.append_data(recon[..., i])

    display(Image(filename='/tmp/temp_recon.gif'))



# will go to another category of utils:
import torch
import psutil
import json
import os
import yaml
from types import SimpleNamespace

def load_config(path): # TODO: will go to utils.py
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return SimpleNamespace(**cfg)

def log_memory_usage(label, log_path="memlog.json"):
    torch.cuda.empty_cache()
    mem = torch.cuda.max_memory_allocated() / (1024 ** 2)  # MB
    record = {"label": label, "memory_MB": mem}

    if os.path.exists(log_path):
        with open(log_path, "r") as f:
            logs = json.load(f)
    else:
        logs = []

    logs.append(record)

    with open(log_path, "w") as f:
        json.dump(logs, f, indent=2)


def log_metrics(label, avg_psnr, avg_ssim, log_path="performancelog.json"):
    record = {"label": label, "psnr": avg_psnr, "ssim": avg_ssim}

    if os.path.exists(log_path):
        with open(log_path, "r") as f:
            logs = json.load(f)
    else:
        logs = []

    logs.append(record)

    with open(log_path, "w") as f:
        json.dump(logs, f, indent=2)        
