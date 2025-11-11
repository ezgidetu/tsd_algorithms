from abc import ABC, abstractmethod
from typing import List, Sequence, Optional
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
    def __init__(self, time_invariant_params, time_variant_params, init_step_size=None):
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
        self.time_invariant_params: List = list(time_invariant_params)
        self.time_variant_params:  List[List] = [list(p_list) for p_list in time_variant_params]
        self.T: int = len(self.time_variant_params)

        # Gradient buffers
        self.time_invariant_grads: List[Optional[object]] = [None] * len(self.time_invariant_params)
        self.time_variant_grads:  List[Optional[List[Optional[object]]]] = [None] * self.T  # Each entry is a list of grads for that timestep

    def zero_grad(self, set_to_none: bool = True):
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

    def accumulate_grad(self, t: int, grads_invariant: Sequence, grads_variant: Sequence):
        """Accumulate gradients from timestep `t`."""
        # time-invariant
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

        # TODO: multiple time_variants

    def step(self):
        """
        Update parameters based on stored gradients.
        Must be implemented in subclass.
        """
        raise NotImplementedError("Subclasses should implement step() or provide run().")
    
    # ---------- external solver API ----------
    def run(self, tsdalgorithm, step_num: int, t_indices):
        """
        Optional. External solvers that own the whole iteration can implement this.
        They should perform their iteration and return a scalar loss for logging. 
        If not overridden, tsdalgorithm.step() will fall back to the classic zero_grad/update/step path.
        """
        raise NotImplementedError