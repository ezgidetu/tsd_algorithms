from abc import ABC, abstractmethod
import threading

import numpy as np
import torch

def _is_tensor(x):  return isinstance(x, torch.Tensor)
def _zeros_like(x):
    return torch.zeros_like(x) if _is_tensor(x) else np.zeros_like(x)
def _zero_(x):
    if _is_tensor(x): x.zero_()
    else: x[...] = 0
def _add_(dst, src):
    if _is_tensor(dst): dst.add_(src)
    else: dst += src

class TSDOptimizer(ABC):
    def __init__(self, time_invariant_params, time_variant_params):
        """
        Base optimizer for dynamic tomography problems.

        :param time_invariant_params: List of parameters shared across all timesteps.
                                      Example: [x0] — the latent static image
        :param time_variant_params: List of parameter lists, one per timestep.
                                    Example: [[theta0], [theta1], ..., [thetaT-1]]

        Two integration modes:
            1) Step-by-step: call zero_grad() -> (algorithm accumulates grads) -> step()
            2) External solver: implement run(algorithm, step_num, t_indices) and the algorithm
            will call it directly (no zero_grad/step needed).                                    
        """
        self.time_invariant_params = list(time_invariant_params)
        self.time_variant_params = [list(p_list) for p_list in time_variant_params]
        self.T = len(self.time_variant_params)

        # Gradient buffers
        self.time_invariant_grads = [None] * len(self.time_invariant_params)
        self.time_variant_grads = [None] * self.T  # Each entry is a list of grads for that timestep

        # Lock protecting time_invariant_grads in single-GPU mode.
        # In multi-GPU mode the per-device buffers (_dev_inv_grads) are used
        # instead, so no lock is needed (one thread per device).
        self._inv_grad_lock = threading.Lock()

        # Multi-GPU replication state — populated by _replicate_to_devices(),
        # consumed and cleared by _reduce_inv_grads().
        # _dev_replicas:  dev_str -> list of pre-copied param tensors
        # _dev_inv_grads: dev_str -> list of per-device accumulated grads
        self._dev_replicas = None
        self._dev_inv_grads = None

        # Optional per-frame state buffer; enable by calling _init_frame_buf() in subclass __init__
        self.frame_buf = None

    def _init_frame_buf(self, shape, device=None, dtype=torch.float32):
        """Allocate a pre-allocated [T, *shape] tensor for storing per-frame state.
        Subclasses call this during __init__ to opt in (e.g. to store x_0 estimates).
        """
        self.frame_buf = torch.empty(self.T, *shape, device=device, dtype=dtype)

    def zero_grad(self, set_to_none=True):
        """
        If set_to_none=True (default): drop all grad buffers.
        If set_to_none=False: allocate/keep and overwrite with zeros.
        """        
        if set_to_none:
            # no grad storage until next backward
            self.time_invariant_grads = [None] * len(self.time_invariant_params)
            self.time_variant_grads   = [None] * self.T
        else:
            # keep storage and zero in-place
            for i, p in enumerate(self.time_invariant_params):
                g = self.time_invariant_grads[i]
                if g is None:
                    self.time_invariant_grads[i] = _zeros_like(p)
                else:
                    _zero_(g)

            for t in range(self.T):
                p_list = self.time_variant_params[t]
                g_list = self.time_variant_grads[t]
                if g_list is None:
                    self.time_variant_grads[t] = [_zeros_like(p) for p in p_list]
                else:
                    if len(g_list) != len(p_list):
                        self.time_variant_grads[t] = [_zeros_like(p) for p in p_list]
                    else:
                        for j, g in enumerate(g_list):
                            if g is None:
                                g_list[j] = _zeros_like(p_list[j])
                            else:
                                _zero_(g)

    # ------------------------------------------------------------------
    # Multi-GPU replication helpers
    # ------------------------------------------------------------------

    def get_inv_param(self, idx, dev):
        """Return a device-local copy of time-invariant param ``idx``.

        During a multi-GPU update batch (after ``_replicate_to_devices`` has
        been called) this returns the pre-copied tensor on ``dev`` — zero PCIe
        cost.  Outside that window it falls back to a plain ``.to(dev)`` call.

        Subclasses should call this instead of ``self.x.to(dev)`` so that the
        base-class replication logic can eliminate per-frame PCIe transfers.
        """
        if self._dev_replicas is not None:
            dev_str = str(dev)
            replicas = self._dev_replicas.get(dev_str)
            if replicas is not None:
                return replicas[idx]
        p = self.time_invariant_params[idx]
        return p if str(p.device) == str(dev) else p.to(dev)

    def _replicate_to_devices(self, dev_strs):
        """Pre-copy time-invariant params to every device; init per-device grad buffers.

        Called once at the start of each multi-GPU ``update_batch``.  After
        this call, ``get_inv_param(idx, dev)`` returns the replica with zero
        PCIe cost.  ``accumulate_grad`` will write invariant grads into
        per-device buffers; ``_reduce_inv_grads`` collapses them afterwards.
        """
        canonical = (str(self.time_invariant_params[0].device)
                     if self.time_invariant_params else 'cpu')
        self._dev_replicas  = {}
        self._dev_inv_grads = {}
        for dev in dev_strs:
            if dev == canonical:
                self._dev_replicas[dev] = self.time_invariant_params  # reference, no copy
            else:
                self._dev_replicas[dev] = [
                    p.to(dev, non_blocking=True) for p in self.time_invariant_params
                ]
            self._dev_inv_grads[dev] = [None] * len(self.time_invariant_params)

    def _reduce_inv_grads(self, canonical_dev):
        """All-reduce per-device inv-grad buffers into ``time_invariant_grads``.

        Called once after ``map_frames_per_device`` completes.  Each device's
        accumulated gradient is moved to ``canonical_dev`` with a single PCIe
        transfer (instead of one transfer per frame) and summed.  Clears the
        per-device state so the next step starts clean.

        All non-blocking D2H copies are launched in parallel before any
        summation, so separate PCIe uplinks (one per source GPU) can transfer
        simultaneously rather than one-at-a-time.
        """
        if self._dev_inv_grads is None:
            return
        import torch
        canonical_str = str(canonical_dev)

        # Launch all non-canonical copies non-blocking first.
        # Each source GPU has its own PCIe uplink, so the transfers can
        # overlap while the canonical-device grads (no copy needed) are
        # processed inline.
        pending = []   # (param_idx, tensor_on_canonical_dev)
        for dev_str, dev_grads in self._dev_inv_grads.items():
            for i, g in enumerate(dev_grads):
                if g is None:
                    continue
                if dev_str == canonical_str:
                    pending.append((i, g))
                else:
                    g_c = g.to(canonical_dev, non_blocking=True)
                    pending.append((i, g_c))

        # One sync ensures all async D2H transfers have landed.
        torch.cuda.synchronize(canonical_dev)

        # Accumulate on canonical device (all tensors are now resident).
        for i, g_c in pending:
            if self.time_invariant_grads[i] is None:
                self.time_invariant_grads[i] = g_c.clone()
            else:
                _add_(self.time_invariant_grads[i], g_c)

        self._dev_inv_grads = None
        self._dev_replicas  = None

    # ------------------------------------------------------------------

    def accumulate_grad(self, t, grads_invariant, grads_variant):
        """Accumulate gradients from timestep ``t``.

        Multi-GPU mode (``_dev_inv_grads`` set): invariant grads accumulate
        into per-device buffers — no locking needed because
        ``map_frames_per_device`` ensures only one thread per device.

        Single-GPU mode: invariant grads accumulate directly into
        ``time_invariant_grads`` under ``_inv_grad_lock``.
        """
        # time-invariant
        if grads_invariant:
            if self._dev_inv_grads is not None:
                # Multi-GPU path: accumulate per-device, no lock needed.
                for i, g in enumerate(grads_invariant):
                    if g is None:
                        continue
                    dev_str = str(g.device) if _is_tensor(g) else 'cpu'
                    dev_grads = self._dev_inv_grads.get(dev_str)
                    if dev_grads is None:  # unexpected device — fall back gracefully
                        dev_grads = [None] * len(self.time_invariant_params)
                        self._dev_inv_grads[dev_str] = dev_grads
                    if dev_grads[i] is None:
                        dev_grads[i] = g.clone() if _is_tensor(g) else np.array(g, copy=True)
                    else:
                        _add_(dev_grads[i], g)
            else:
                # Single-GPU path: accumulate directly under lock.
                with self._inv_grad_lock:
                    for i, g in enumerate(grads_invariant):
                        if g is None:  # allow sparse/no-op contributions
                            continue
                        if self.time_invariant_grads[i] is None:
                            self.time_invariant_grads[i] = g.clone() if _is_tensor(g) else np.array(g, copy=True)
                        else:
                            _add_(self.time_invariant_grads[i], g)

        # time-variant 
        if self.time_variant_grads[t] is None:
            self.time_variant_grads[t] = [
                (gi.clone() if _is_tensor(gi) else np.array(gi, copy=True)) if gi is not None else None
                for gi in grads_variant
            ]
        else:
            g_list = self.time_variant_grads[t]
            if len(g_list) != len(grads_variant):
                g_list[:] = [
                    (gi.clone() if _is_tensor(gi) else np.array(gi, copy=True)) if gi is not None else None
                    for gi in grads_variant
                ]
            else:
                for j, gi in enumerate(grads_variant):
                    if gi is None:
                        continue
                    if g_list[j] is None:
                        g_list[j] = gi.clone() if _is_tensor(gi) else np.array(gi, copy=True)
                    else:
                        _add_(g_list[j], gi)


    def step(self):
        """
        Update parameters using accumulated gradients (time_variant_grads, time_invariant_grads).
        Must be implemented in subclass.
        """
        raise NotImplementedError("Subclasses should implement step() or provide run().")

    # ---------- external solver API ----------
    def run(self, tsdalgorithm, step_num, t_indices):
        """
        Optional. External solvers that own the whole iteration can implement this.
        They should perform their iteration and return a scalar loss for logging. 
        If not overridden, tsdalgorithm.step() will fall back to the classic zero_grad/update/step path.
        """
        raise NotImplementedError
    


class SimpleGDOptimizer(TSDOptimizer):
    def __init__(self, time_invariant_params, time_variant_params, learning_rate_inv=1e-2, learning_rate_var=1e-2):
        super().__init__(time_invariant_params, time_variant_params)
        self.lrinv = float(learning_rate_inv)
        self.lrvar = float(learning_rate_var)

    def step(self):
        # --- update time-invariant params (e.g., x) ---
        for i, (p, g) in enumerate(zip(self.time_invariant_params, self.time_invariant_grads)):
            if g is not None:
                self.time_invariant_params[i] -= self.lrinv * g

        # --- update time-variant params (e.g., motion per frame) ---
        for t in range(self.T):
            g_t = self.time_variant_grads[t]
            p_t = self.time_variant_params[t]
            if g_t is not None:
                for i, (p, g) in enumerate(zip(p_t, g_t)):
                    p_t[i] -= self.lrvar * g

        return self.time_invariant_params, self.time_variant_params

