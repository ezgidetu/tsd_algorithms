import napari, dask.array as da
from pathlib import Path

out = Path("output_mirt_walnut_motion_compare_1206")

# One shared mapping for all layers — napari's per-layer auto-contrast picks
# different limits per layer (and saturates the gt), making grayscales
# incomparable. Same clim = same gray for the same attenuation value.
CLIM = (0.0, 0.06)

v = napari.Viewer()
v.add_image(da.from_zarr(str(out / "gt_movie.zarr")), name="gt", contrast_limits=CLIM)
for case in ["no_motion", "groundtruth_motion", "learned_motion", "learned_motion_temporal_prior"]:
    v.add_image(da.from_zarr(str(out / case / "recon_movie.zarr")), name=case,
                visible=False, contrast_limits=CLIM)
v.dims.ndisplay = 3
napari.run()
