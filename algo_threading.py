from abc import ABC, abstractmethod
from contextlib import nullcontext

import numpy as np
import torch

from tomosipo_dynamic.DynamicData import dynamic_data, is_dynamic_data
from tsd_algorithms.prior import ZeroPrior, TemporalPrior
from tsd_algorithms.optim import TSDOptimizer


class TSDAlgorithm(ABC):
    def __init__(
            self,
            A,                         # tsd.dynamicoperator
            y,                         # projections: torch.Tensor or np.ndarray
            *,
            prior = None,               # TSDPrior (R_x / R_seq)
            variant_prior = None,       # VariantParamPrior (R_phi)
            invariant_prior = None,     # InvariantParamPrior (R_theta)
            data_loss = None,           # callable
            optimizer,                  # TSDOptimizer or torch.optim.Optimizer
            config = None,
        ):

            self._A = A
            self._y = y
            self.T = A.num_bins

            self._config = config or object()
            self.device = getattr(
                self._config,
                "device",
                torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            )
            self.B = getattr(self._config, "batch_size", A.num_bins)

            # --- backend ---
            if isinstance(self._y, torch.Tensor):
                self.backend = "torch"
                # Keep y on CPU; pin memory so H2D copies are async and fast.
                # .to(device, non_blocking=True) at point of use overlaps the
                # transfer with ASTRA compute — overhead < 2 % per frame.
                if self._y.device.type == "cpu" and not self._y.is_pinned():
                    self._y = self._y.pin_memory()
            elif isinstance(self._y, np.ndarray):
                self.backend = "numpy"
            else:
                raise TypeError(
                    f"Unsupported data type for y: {type(self._y)!r}. "
                    "Expected torch.Tensor or np.ndarray."
                )

            # --- optimization / prior / loss ---
            self._optimizer = optimizer
            self._opt_vars = {}
            self.is_torch = self.backend == "torch"
            self.no_grad_ctx = nullcontext() if self.is_torch else torch.no_grad()

            self.prior = prior if prior is not None else ZeroPrior()
            self.variant_prior = variant_prior      # R_phi: acts on φ_k directly
            self.invariant_prior = invariant_prior  # R_theta: acts on θ directly
            self._data_loss_fn = data_loss
            self.loss_history = []

            # frame cache: maps frame index -> cached x_t (used by temporal prior)
            self._x_cache = {}

    # ---------- subclass methods ----------
    @abstractmethod
    def generate_xt(self, t, requires_grad=False):
        """
        Subclass defines how to generate x_t (sampling from or applying a model, through a motion operator, etc.).
        Must be differentiable if user wants gradients to flow back.
        """
        raise NotImplementedError("Subclasses must implement the generate_xt() method.")

    def set_eval_mode(self):
        """Put networks (if any) into eval() mode. No-op by default."""
        pass

    # ---------- methods that can be overridden by subclass ----------

    def update_frame(self, t):
        """
        One per-frame step:
          1) x_t = generate_xt(t), moved to the device assigned to frame t
          2) pred_t, grad_x_t = backward_upstream_grad(x_t, t)
          3) backward_downstream_grad(x_t, grad_x_t, t)  — propagate to params
          4) return data loss for logging
        """
        x_t = self._generate_xt_for_frame(t, requires_grad=True)
        pred_t, grad_x_t = self.backward_upstream_grad(x_t, t)
        self.backward_downstream_grad(x_t, grad_x_t, t)
        # Update frame cache only when a temporal prior is active
        if isinstance(self.prior, TemporalPrior):
            self._x_cache[t] = x_t.detach() if isinstance(x_t, torch.Tensor) else x_t
        return self.data_loss(pred_t, t)

    def _generate_xt_for_frame(self, t, requires_grad=False):
        """
        Calls generate_xt(t) and moves the result to the device assigned to
        frame t.  The .to() is differentiable so gradients flow back through
        any cross-device copy.  Subclasses need not override this.
        """
        x_t = self.generate_xt(t, requires_grad=requires_grad)
        target = self._A.device_for(t)
        if isinstance(x_t, torch.Tensor) and str(x_t.device) != target:
            x_t = x_t.to(target)
        return x_t

    def update_batch(self, t_indices):
        """
        Loop update_frame over indices, parallelised across GPUs when
        multiple devices are available.

        Uses ``map_frames_per_device`` so that frames assigned to the same GPU
        are always processed sequentially within a single worker thread.  This
        prevents concurrent writes to any shared per-device GPU buffer (e.g. the
        persistent grid-sample buffer in the MIRT warp kernel) without requiring
        any locking inside subclass code.

        Multi-GPU + TSDOptimizer: pre-replicates time-invariant params to each
        device so that ``get_inv_param(idx, dev)`` is free (no PCIe per frame),
        then all-reduces per-device gradients back to the canonical device after
        all frames finish (one PCIe transfer per non-canonical device per step
        instead of one per frame).
        """
        if isinstance(t_indices, torch.Tensor):
            t_list = t_indices.tolist()
        else:
            t_list = list(np.asarray(t_indices).tolist())
        t_list = [int(t) for t in t_list]

        multi_gpu = getattr(self._A, '_pool', None) is not None
        if multi_gpu and isinstance(self._optimizer, TSDOptimizer):
            dev_strs = [f'cuda:{d}' for d in self._A._devices]
            self._optimizer._replicate_to_devices(dev_strs)

        losses = self._A.map_frames_per_device(self.update_frame, t_list)

        if multi_gpu and isinstance(self._optimizer, TSDOptimizer):
            self._optimizer._reduce_inv_grads(self.device)

        return sum(losses.values()) / max(1, len(t_list))

    def backward_downstream_grad(self, x_t, grad_x_t, t):
        """
        Default: accumulate gradients on optimizer's time-variant params.
        Adds ∇_{φ_k} R_phi directly when a variant_prior is set.
        Subclasses using autograd (e.g., TDDIP) should override this
        to call x_t.backward(grad_x_t) instead.
        """
        grads_variant = [grad_x_t]
        if self.variant_prior is not None and isinstance(self._optimizer, TSDOptimizer):
            p_t = self._optimizer.time_variant_params[t]
            if p_t:
                g_phi = self.variant_prior.grad_phi_k(p_t[0], t, self)
                grads_variant = [grad_x_t + g_phi]
        self._optimizer.accumulate_grad(t, grads_invariant=[], grads_variant=grads_variant)
        # If the optimizer maintains a per-frame state buffer, fill it in-place
        fb = getattr(self._optimizer, 'frame_buf', None)
        if fb is not None:
            fb[t].copy_(x_t)

    def backward_upstream_grad(self, x_t, t):
        """
        Default quadratic data fidelity:
            pred_t = A_t(x_t)
            grad_x_t = (2/B) * A_t^T(pred_t - y_t)
        Override for Poisson/robust models as needed.

        Uses local tensors (no shared instance buffers) so that multiple
        worker threads can call this concurrently on different frames.
        """
        A_t = self._A[t]
        dev = self._A.device_for(t) if self.is_torch else None
        y_t = self._y[t].to(dev, non_blocking=True) if self.is_torch else self._y[t]

        with self.no_grad_ctx:
            pred_t = A_t(x_t)
            residual = pred_t - y_t
            grad_data = A_t.T(residual)
            grad_data *= (2.0 / self.B)

            # prior term (ZeroPrior returns 0 * x_t)
            grad_prior = self.prior.grad_x_t(x_t=x_t, t=t, algo=self)
            grad_x_t = grad_data + grad_prior
            # TODO: be careful about scaling the grad wrt \theta: because of stochastic grad: K/B
        return pred_t, grad_x_t

    def data_loss(self, pred_t, t):
        dev = self._A.device_for(t) if self.is_torch else None
        y_t = self._y[t].to(dev, non_blocking=True) if self.is_torch else self._y[t]

        if self._data_loss_fn is not None:
            if self.is_torch:
                loss_val = self._data_loss_fn(
                    pred_t.unsqueeze(0),
                    y_t.unsqueeze(0)
                )
                return float(loss_val.detach().item())
            else:
                return float(self._data_loss_fn(pred_t, y_t))

        # if data_loss is not provided
        if self.is_torch:
            diff = pred_t - y_t
            return float(torch.mean(diff * diff).detach().item())

        diff = pred_t - y_t
        return float(np.mean(diff * diff, dtype=np.float64))

    def total_loss(self, pred_t, x_t, t):
        return self.data_loss(pred_t, t) + float(self.prior.loss_x_t(x_t=x_t, t=t, algo=self))
    
    # ---------- drivers ----------
    def get_opt_vars(self):
        return self._opt_vars
    
    def get_x_dyn(self):
        def frame_fn(t):
            return self.generate_xt(t, requires_grad=False)
        return dynamic_data(
            geometry=self._A.time_stacked_volume_geometry,
            frame_fn=frame_fn,
        )

    def run(self, num_steps):
        for step in range(num_steps):
            avg_loss, t_idx = self.step(step)
        return self.get_x_dyn(), self.get_opt_vars()
                
    def _select_indices(self):
        is_bc = getattr(self._config, "is_batch_consistent_stepping", False)

        if is_bc:
            # anchor on [0, T-1]
            anchor = (
                torch.randint(0, self.T, (1,), device=self.device).item()
                if self.is_torch
                else int(np.random.randint(0, self.T))
            )

            start = min(anchor, self.T - self.B)
            end   = min(start + self.B, self.T)

            if self.is_torch:
                return torch.arange(start, end, device=self.device)
            else:
                return np.arange(start, end, dtype=np.int64)

        if self.is_torch:
            return torch.randint(0, self.T, (self.B,), device=self.device)

        return np.random.randint(0, self.T, size=(self.B,), dtype=np.int64)

    def step(self, step_num):
        t_idx = self._select_indices()

        self._optimizer.zero_grad()
        avg_loss = float(self.update_batch(t_idx))

        # Add ∇_θ R_theta directly to time-invariant gradient buffers
        if self.invariant_prior is not None and isinstance(self._optimizer, TSDOptimizer):
            p_inv = self._optimizer.time_invariant_params
            if p_inv:
                g_theta = self.invariant_prior.grad_theta(p_inv[0], self)
                self._optimizer.accumulate_grad(0, grads_invariant=[g_theta], grads_variant=[])

        self._opt_vars = self._optimizer.step()

        self.loss_history.append(avg_loss)
        self.log_status(step_num, avg_loss)
        return avg_loss, t_idx

    def evaluate(self, x_gt=None, metric_fn=None):       
        self.set_eval_mode()

        with self.no_grad_ctx:
            # --- Case 1: x_gt is DynamicData → use DynamicData recon ---
            if is_dynamic_data(x_gt):
                def frame_fn(t):
                    xt = self.generate_xt(t, requires_grad=False)
                    if self.is_torch:
                        return xt.detach().cpu().numpy()
                    return xt

                recon = dynamic_data(geometry=x_gt.geometry, frame_fn=frame_fn)

                if metric_fn is None:
                    return recon, None

                metrics = metric_fn(recon, x_gt, T=self.T, algo=self)
                return recon, metrics

            # --- Case 2: materialized reconstruction (numpy/torch array) ---
            frames = [self.generate_xt(t, requires_grad=False) for t in range(self.T)]
            if self.is_torch:
                recon = torch.stack(frames, dim=0)
            else:
                recon = np.stack(frames, axis=0)

            if x_gt is None:
                print("Ground truth not provided. Skipping metric computation.")
                return recon, None

            if metric_fn is None:
                return recon, None

            metrics = metric_fn(recon, x_gt, T=self.T, algo=self)
            return recon, metrics

    def log_status(self, step, loss):
        if step % getattr(self._config, "save_period", 20) == 0:
            print(f"[Step {step}] Loss: {loss:.4f}")
