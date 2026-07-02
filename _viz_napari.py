import sys
import napari, dask.array as da
from pathlib import Path

# Output folder from the command line (falls back to a default).
out = Path(sys.argv[1] if len(sys.argv) > 1 else "output_mirt_walnut_motion_compare_0616")

# One shared mapping for all layers — napari's per-layer auto-contrast picks
# different limits per layer (and saturates the gt), making grayscales
# incomparable. Same clim = same gray for the same attenuation value.
CLIM = (0.0, 0.06)

v = napari.Viewer()

# Ground-truth movie at the top level, if present.
gt = out / "gt_movie.zarr"
if gt.is_dir():
    v.add_image(da.from_zarr(str(gt)), name="gt", contrast_limits=CLIM)

# Auto-discover every case subdir that actually holds a recon_movie.zarr,
# so stale/renamed case names can never point at a missing store.
cases = sorted(p.parent.name for p in out.glob("*/recon_movie.zarr"))
if not cases:
    sys.exit(f"No */recon_movie.zarr stores found under {out}")
for case in cases:
    v.add_image(da.from_zarr(str(out / case / "recon_movie.zarr")), name=case,
                visible=False, contrast_limits=CLIM)

v.dims.ndisplay = 3
napari.run()
