"""Save dynamic reconstructions to disk frame by frame and view them in napari.

On the server, write the result to disk frame by frame

    from tsd_algorithms.viz import to_zarr
    x_dyn, _ = solver.run(n_iter)
    to_zarr(x_dyn, "recon.zarr", downsample=2)

then copy the store to your machine and open it with a time slider and a
rotatable 3D view

    from tsd_algorithms.viz import view_dynamic
    view_dynamic("recon.zarr")

or simply run napari recon.zarr. zarr, napari and matplotlib are optional, each
imported only by the function that needs it. pip install "tsd_algorithms[viz]"
installs them all.
"""

import numpy as np


def _to_numpy(frame):
    if hasattr(frame, "detach"):          # torch tensor (possibly on GPU)
        return frame.detach().cpu().numpy()
    return np.asarray(frame)


def _volume(vol3d):
    vol3d = _to_numpy(vol3d)
    if vol3d.ndim != 3:
        raise ValueError(f"Expected a (Nz, Ny, Nx) volume, got shape {vol3d.shape}")
    return vol3d


def to_zarr(source, path, downsample=1):
    """Write a dynamic sequence into a zarr store, one frame at a time.

    source is a DynamicData or anything indexable as source[t] with
    len(source) frames. The full (T, *vol) array is never built, each frame is
    generated, downsampled, written and dropped. Every frame is its own chunk,
    so napari's time slider loads one frame at a time.
    """
    try:
        import zarr
    except ImportError:
        raise ImportError('to_zarr needs zarr: pip install "tsd_algorithms[viz]"')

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


def _three_panels(images, panel_titles, title, save_path, cmap, vmin=None, vmax=None,
                  wspace=0.02, pad_inches=0.02):
    """Show or save three images side by side."""
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 3, figsize=(9, 3), gridspec_kw={"wspace": wspace})
    for ax, image, panel_title in zip(axs, images, panel_titles):
        ax.imshow(image, origin="upper", cmap=cmap, vmin=vmin, vmax=vmax)
        if panel_title:
            ax.set_title(panel_title)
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


def center_slices_montage(vol3d, title=None, save_path=None, cmap="gray",
                          vmin=None, vmax=None, slice_titles=True,
                          wspace=0.02, pad_inches=0.02):
    """Show or save the three orthogonal central slices of a (Nz, Ny, Nx) volume."""
    vol3d = _volume(vol3d)
    cz, cy, cx = (n // 2 for n in vol3d.shape)
    titles = (("Z-center (XY plane)", "Y-center (XZ plane)", "X-center (YZ plane)")
              if slice_titles else (None, None, None))
    _three_panels((vol3d[cz, :, :], vol3d[:, cy, :], vol3d[:, :, cx]), titles, title,
                  save_path, cmap, vmin, vmax, wspace, pad_inches)


def mip_montage(vol3d, title=None, save_path=None, cmap="gray"):
    """Show or save the three orthogonal maximum intensity projections of a (Nz, Ny, Nx) volume."""
    vol3d = _volume(vol3d)
    _three_panels([vol3d.max(axis=a) for a in range(3)],
                  ("MIP over Z (XY)", "MIP over Y (XZ)", "MIP over X (YZ)"),
                  title, save_path, cmap)


def view_dynamic(path, rendering="mip", block=True):
    """Open a store written by to_zarr in napari, with a time slider and a 3D view.

    rendering is napari's 3D mode ('mip', 'attenuated_mip', 'iso', ...).
    block=True enters the Qt event loop. Use block=False inside IPython, where
    napari runs its own loop.
    """
    try:
        import napari
        import dask.array as da
    except ImportError:
        raise ImportError('view_dynamic needs napari: pip install "tsd_algorithms[viz]"')

    data = da.from_zarr(str(path))

    # Contrast from frame 0 only, so the whole lazy array is never read.
    f0 = np.asarray(data[0])
    lo, hi = float(f0.min()), float(f0.max())
    viewer = napari.Viewer()
    viewer.add_image(data, name="reconstruction", rendering=rendering,
                     contrast_limits=(lo, hi if hi > lo else lo + 1.0))
    viewer.dims.ndisplay = min(3, data.ndim - 1)
    if block:
        napari.run()
    return viewer
