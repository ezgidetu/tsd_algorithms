import sys
import napari, dask.array as da
from pathlib import Path

# Output folder from the command line (falls back to a default).
out = Path(sys.argv[1] if len(sys.argv) > 1 else "spect_TSD_TDDIP_output/veriton_12head/viz/recon_movie.zarr")

# One shared mapping for all layers — napari's per-layer auto-contrast picks
# different limits per layer (and saturates the gt), making grayscales
# incomparable. Same clim = same gray for the same attenuation value.
CLIM = (0.0, 0.06)

v = napari.Viewer()

# Ground-truth movie at the top level, if present.
n_layers = 0
gt = out / "gt_movie.zarr"
if gt.is_dir():
    v.add_image(da.from_zarr(str(gt)), name="gt", contrast_limits=CLIM)
    n_layers += 1

# Other top-level stores (e.g. the lava demos' movie.zarr): napari
# auto-contrast, since CLIM is tuned to the walnut attenuation range.
for p in sorted(out.glob("*.zarr")):
    if p.name != "gt_movie.zarr":
        v.add_image(da.from_zarr(str(p)), name=p.stem)
        n_layers += 1

# Auto-discover every case subdir that actually holds a recon_movie.zarr,
# so stale/renamed case names can never point at a missing store.
cases = sorted(p.parent.name for p in out.glob("*/recon_movie.zarr"))
for case in cases:
    v.add_image(da.from_zarr(str(out / case / "recon_movie.zarr")), name=case,
                visible=False, contrast_limits=CLIM)
if n_layers + len(cases) == 0:
    sys.exit(f"No zarr stores found under {out}")

v.dims.ndisplay = 3
napari.run()
