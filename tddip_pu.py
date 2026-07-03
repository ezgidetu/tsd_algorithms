import importlib
import numpy as np
import torch

from tomosipo_dynamic.DynamicData import is_dynamic_data
from tsd_algorithms.tddip import TDDIPAlgorithm, load_config


def tddip_pu(A, y, config_path=None, config=None, x_gt=None, solver=None):
    if config is None:
        config = load_config(config_path)

    torch.manual_seed(config.seed)
    if not hasattr(config, "device"):
        config.device = y.device if isinstance(y, torch.Tensor) and y.is_cuda else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    model = importlib.import_module(f"tsd_algorithms.models.{config.model.lower()}")

    new_solver = solver is None
    if new_solver:
        solver = TDDIPPUAlgorithm(A, y, model, config)

    if not getattr(config, "istest", False):
        recon = solver.run(config.n_iter)
        return (recon, solver) if new_solver else recon

    recon, metrics = solver.evaluate(x_gt)
    return (recon, metrics, solver) if new_solver else (recon, metrics)


class TDDIPPUAlgorithm(TDDIPAlgorithm):
    """TD-DIP with progressive unbinning.

    A and y arrive at the target binning T. The solver starts with every
    projection in a single bin and doubles the bin count after every
    ``config.split_every`` iterations until the target binning is reached,
    rebinning A in place and regrouping y at each split. The latent
    trajectory keeps the same endpoints throughout and is re-interpolated
    at each binning, so coarse-stage latents are refinements of the same
    path the final stage uses.

    y must be the stacked sinogram at the target binning (T, rows, P, cols);
    T must be a power of two so every intermediate binning regroups the
    projections into equal bins.
    """

    def __init__(self, A, y, model, config):
        if len(A._devices) > 1:
            raise ValueError(
                "TDDIPPUAlgorithm is single-GPU: multi-GPU workers replicate A "
                "at spawn and would desync when A is rebinned mid-run."
            )
        if is_dynamic_data(y):
            raise TypeError(
                "TDDIPPUAlgorithm needs the stacked sinogram to regroup at each "
                "split; DynamicData y is not supported."
            )
        T = A.num_bins
        if T & (T - 1) != 0:
            raise ValueError(
                f"Target num_bins ({T}) must be a power of two for the "
                "doubling split schedule."
            )

        super().__init__(A, y, model, config)

        self.split_every = int(config.split_every)
        self._target_T = T
        self._target_B = self.B
        self._z_start = self.z[0].clone()
        self._z_end = self.z[-1].clone()

        # Keep the sinogram once in angle-stacked form (R, T*P, C); at each
        # binning A._coerce_range_shape regroups it to (T, R, P, C), since
        # sequential binning makes the angle sequence bin-major.
        T0, R, P0, C = self._y.shape
        if isinstance(self._y, torch.Tensor):
            self._y_angles = (self._y.permute(1, 0, 2, 3)
                              .reshape(R, T0 * P0, C).contiguous())
        else:
            self._y_angles = np.ascontiguousarray(
                np.transpose(self._y, (1, 0, 2, 3)).reshape(R, T0 * P0, C))

        self._set_binning(1)

    def _make_z(self, num_bins):
        if num_bins > 1:
            return torch.stack([
                self._z_start + (self._z_end - self._z_start) * (t / (num_bins - 1))
                for t in range(num_bins)
            ], dim=0)
        return self._z_start.unsqueeze(0)

    def _set_binning(self, num_bins):
        self._A.rebin(num_bins=num_bins)
        self.T = self._A.num_bins
        self.B = min(self._target_B, self.T)
        self.z = self._make_z(self.T)
        y = self._A._coerce_range_shape(self._y_angles)
        if isinstance(y, torch.Tensor) and y.device.type == "cpu":
            y = y.pin_memory()
        self._y = y
        self._x_cache = {}
        self._active_frames = list(range(self.T))
        self._sweep_queue = []

    def run(self, num_steps):
        for step_num in range(num_steps):
            if (step_num > 0 and step_num % self.split_every == 0
                    and self.T < self._target_T):
                self._set_binning(min(2 * self.T, self._target_T))
            self.step(step_num)
        return self.get_x_dyn(), self.get_opt_vars()
