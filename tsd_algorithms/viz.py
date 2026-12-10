"""Display dynamic reconstructions: export on the server, inspect locally.

    # on the server — stream the result to disk, frame by frame
    from tsd_algorithms.viz import to_zarr
    x_dyn, _ = solver.run(n_iter)
    to_zarr(x_dyn, "recon.zarr", downsample=2)

    # on your machine (pip install "napari[all]") — copy/sshfs the store, then
    from tsd_algorithms.viz import view_dynamic
    view_dynamic("recon.zarr")     # time slider + rotatable 3D volume
    # or simply:  napari recon.zarr

zarr (server) and napari (local) are soft dependencies, imported only inside
the function that needs them.
"""

import numpy as np


def _to_numpy(frame):
    if hasattr(frame, "detach"):          # torch tensor (possibly on GPU)
        return frame.detach().cpu().numpy()
    return np.asarray(frame)


def to_zarr(source, path, downsample=1):
    """Stream a dynamic sequence into a zarr store, one frame at a time.

    source: DynamicData (lazy frame_fn) or anything indexable as source[t]
    with len(source) frames.  Never materializes the full (T, *vol) array —
    each frame is generated (e.g. via prior_map), downsampled, written, and
    dropped.  One frame per chunk, so napari's time slider loads single
    frames; zarr's default blosc compression shrinks the store for transfer.
    """
    try:
        import zarr
    except ImportError:
        raise ImportError("to_zarr needs zarr on this machine: pip install zarr")

    ds = int(downsample)
    T = len(source)
    f0 = _to_numpy(source[0])
    sl = tuple(slice(None, None, ds) for _ in range(f0.ndim))
    f0 = np.ascontiguousarray(f0[sl])

    arr = zarr.open(str(path), mode="w", shape=(T, *f0.shape),
                    chunks=(1, *f0.shape), dtype="float32")
    arr[0] = f0
    for t in range(1, T):
        arr[t] = np.ascontiguousarray(_to_numpy(source[t])[sl])
    return str(path)


def center_slices_montage(vol3d, title=None, save_path=None, cmap="gray",
                          vmin=None, vmax=None, slice_titles=True,
                          wspace=0.02, pad_inches=0.02):
    """Show/save 3 orthogonal central slices from a (Nz, Ny, Nx) volume."""
    import matplotlib.pyplot as plt

    vol3d = _to_numpy(vol3d)
    assert vol3d.ndim == 3, "Expected (Nz, Ny, Nx)"
    Nz, Ny, Nx = vol3d.shape
    cz, cy, cx = Nz // 2, Ny // 2, Nx // 2

    fig, axs = plt.subplots(1, 3, figsize=(9, 3), gridspec_kw={"wspace": wspace})
    axs[0].imshow(vol3d[cz, :, :], origin="upper", cmap=cmap, vmin=vmin, vmax=vmax)
    axs[1].imshow(vol3d[:, cy, :], origin="upper", cmap=cmap, vmin=vmin, vmax=vmax)
    axs[2].imshow(vol3d[:, :, cx], origin="upper", cmap=cmap, vmin=vmin, vmax=vmax)
    if slice_titles:
        axs[0].set_title("Z-center (XY plane)")
        axs[1].set_title("Y-center (XZ plane)")
        axs[2].set_title("X-center (YZ plane)")
    for ax in axs:
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=12)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.9 if title else 1,
                        wspace=wspace)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", pad_inches=pad_inches)
        plt.close(fig)
    else:
        plt.show()


def mip_montage(vol3d, title=None, save_path=None, cmap="gray"):
    """Show/save 3 orthogonal Maximum Intensity Projections from a (Nz, Ny, Nx) volume."""
    import matplotlib.pyplot as plt

    vol3d = _to_numpy(vol3d)
    assert vol3d.ndim == 3, "Expected (Nz, Ny, Nx)"
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    axs[0].imshow(vol3d.max(axis=0), origin="upper", cmap=cmap)
    axs[0].set_title("MIP over Z (XY)")
    axs[1].imshow(vol3d.max(axis=1), origin="upper", cmap=cmap)
    axs[1].set_title("MIP over Y (XZ)")
    axs[2].imshow(vol3d.max(axis=2), origin="upper", cmap=cmap)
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


def view_dynamic(path, rendering="mip", block=True):
    """Open napari on a store written by to_zarr: time slider + 3D rotation.

    `rendering` is napari's 3D mode ('mip', 'attenuated_mip', 'iso', ...).
    block=True enters the Qt event loop (use block=False inside IPython,
    where napari integrates itself).
    """
    try:
        import napari
    except ImportError:
        raise ImportError(
            "view_dynamic needs napari (local machine): pip install 'napari[all]'"
        )
    import dask.array as da                # ships with napari

    data = da.from_zarr(str(path))

    # Contrast from frame 0 only — never scan the whole lazy array.
    f0 = np.asarray(data[0])
    lo, hi = float(f0.min()), float(f0.max())
    viewer = napari.view_image(data, name="reconstruction", rendering=rendering,
                               contrast_limits=(lo, hi if hi > lo else lo + 1.0))
    viewer.dims.ndisplay = min(3, data.ndim - 1)
    if block:
        napari.run()
    return viewer
