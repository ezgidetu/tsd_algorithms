from abc import ABC, abstractmethod

import numpy as np
import torch


def _is_tensor(x):
    return isinstance(x, torch.Tensor)


def _add_(dst, src):
    if _is_tensor(dst):
        dst.add_(src)
    else:
        dst += src


# ---------------------------------------------------------------------------
# TSDOptimizer base
# ---------------------------------------------------------------------------

class TSDOptimizer(ABC):
    """Base optimizer for dynamic tomography solvers.

    Manages time-invariant parameters θ (shared across frames) and
    time-variant parameters {φ_t} (one set per frame).

    Subclasses implement step() and, if gradient accumulation differs from
    the default explicit-buffer approach, override accumulate_grad() and
    get_time_invariant_grads().
    """

    def __init__(self, time_invariant_params, time_variant_params):
        self.time_invariant_params = list(time_invariant_params)
        self.time_variant_params   = [list(p_list) for p_list in time_variant_params]
        self.T = len(self.time_variant_params)

        self.time_invariant_grads = [None] * len(self.time_invariant_params)
        self.time_variant_grads   = [None] * self.T

    def get_time_invariant_grads(self):
        """Return invariant gradients. Autograd-based subclasses return p.grad instead."""
        return self.time_invariant_grads

    def zero_grad(self):
        self.time_invariant_grads = [None] * len(self.time_invariant_params)
        self.time_variant_grads   = [None] * self.T

    def accumulate_grad(self, t, grads_invariant, grads_variant):
        """Accumulate gradient contributions from frame t into internal buffers."""
        for i, g in enumerate(grads_invariant):
            if g is None:
                continue
            if self.time_invariant_grads[i] is None:
                self.time_invariant_grads[i] = (g.clone() if _is_tensor(g)
                                                else np.array(g, copy=True))
            else:
                _add_(self.time_invariant_grads[i], g)

        if not grads_variant:
            return
        if self.time_variant_grads[t] is None:
            self.time_variant_grads[t] = [
                (gi.clone() if _is_tensor(gi) else np.array(gi, copy=True))
                if gi is not None else None
                for gi in grads_variant
            ]
        else:
            g_list = self.time_variant_grads[t]
            if len(g_list) != len(grads_variant):
                g_list[:] = [
                    (gi.clone() if _is_tensor(gi) else np.array(gi, copy=True))
                    if gi is not None else None
                    for gi in grads_variant
                ]
            else:
                for j, gi in enumerate(grads_variant):
                    if gi is None:
                        continue
                    if g_list[j] is None:
                        g_list[j] = (gi.clone() if _is_tensor(gi)
                                     else np.array(gi, copy=True))
                    else:
                        _add_(g_list[j], gi)

    @abstractmethod
    def step(self):
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Concrete optimizers
# ---------------------------------------------------------------------------

class GDOptimizer(TSDOptimizer):
    """Gradient descent with separate step sizes for invariant and variant params."""

    def __init__(self, time_invariant_params, time_variant_params,
                 learning_rate_inv=1e-2, learning_rate_var=1e-2):
        super().__init__(time_invariant_params, time_variant_params)
        self.lrinv = float(learning_rate_inv)
        self.lrvar = float(learning_rate_var)

    def step(self):
        # Fused in-place updates (param.add_(g, alpha=-lr)) avoid allocating a
        # full-size `lr * g` temporary — critical at 512^3 where that temporary
        # is 512 MiB per invariant param.
        for i, g in enumerate(self.time_invariant_grads):
            if g is not None:
                self.time_invariant_params[i].add_(g, alpha=-self.lrinv)

        for t in range(self.T):
            g_t = self.time_variant_grads[t]
            p_t = self.time_variant_params[t]
            if g_t is not None:
                for i, g in enumerate(g_t):
                    p_t[i].add_(g, alpha=-self.lrvar)

        return self.time_invariant_params, self.time_variant_params


class AdamOptimizer(TSDOptimizer):
    """Wraps a torch.optim.Optimizer (typically Adam) as a TSDOptimizer.

    Gradient accumulation from backward() goes into p.grad automatically.
    accumulate_grad() handles any additional terms (e.g. R_theta regularizer gradients)
    that don't come from autograd.
    """

    def __init__(self, nn_params: list, adam):
        super().__init__(time_invariant_params=nn_params, time_variant_params=[])
        self._adam = adam

    @classmethod
    def from_optimizer(cls, opt):
        """Build from any torch.optim.Optimizer by extracting param_groups."""
        params = [p for group in opt.param_groups for p in group['params']]
        return cls(params, opt)

    def get_time_invariant_grads(self):
        return [p.grad for p in self.time_invariant_params]

    def zero_grad(self, set_to_none=True):
        self._adam.zero_grad(set_to_none=set_to_none)
        self.time_invariant_grads = [None] * len(self.time_invariant_params)
        self.time_variant_grads   = []

    def accumulate_grad(self, t, grads_invariant, grads_variant):
        # Autograd accumulates p.grad from backward(). Additional gradient
        # terms (e.g. R_theta) are added directly to p.grad here.
        # time_variant_params is always [] (see __init__), so there is nowhere
        # to put a per-frame gradient — fail loudly instead of silently
        # dropping it (e.g. a plain identity prior_map + AdamOptimizer combo
        # would otherwise never update phi_t).
        if any(g is not None for g in grads_variant):
            raise NotImplementedError(
                f"AdamOptimizer has no time-variant parameters and cannot "
                f"apply the per-frame gradient produced for frame {t}. Use "
                "GDOptimizer (or another TSDOptimizer with time-variant "
                "support) for algorithms/regularizers that update per-frame "
                "parameters."
            )
        for p, g in zip(self.time_invariant_params, grads_invariant):
            if g is None:
                continue
            if p.grad is None:
                p.grad = (g.clone() if _is_tensor(g)
                          else torch.as_tensor(g, dtype=p.dtype, device=p.device))
            else:
                p.grad.add_(g)

    def step(self):
        self._adam.step()
        return self.time_invariant_params, []


class CGOptimizer(TSDOptimizer):
    """Per-frame conjugate gradient solver for diffusion-based methods (DDS).

    The per-frame parameter phi_t = time_variant_params[t][0] holds the clean
    proxy x̂^(0|τ) on entry (written by prior_map).  Given the upstream gradient
    g_t in time_variant_grads[t][0], it solves
        (I + γ A_t^T A_t) δ_t = -(γ/2) g_t
    and writes the corrected x̃_t = x̂_t + δ_t back into phi_t in place.
    """

    def __init__(self, time_variant_params, matvec_fn, gamma, n_iter=10,
                 tol=0.0, device_fn=None, clamp=None):
        super().__init__(time_invariant_params=[], time_variant_params=time_variant_params)
        self.matvec_fn = matvec_fn
        self.gamma     = float(gamma)
        self.n_iter    = int(n_iter)
        self.tol       = float(tol)
        self.device_fn = device_fn
        self.clamp     = clamp

    def step(self):
        with torch.no_grad():
            for t in range(self.T):
                if self.time_variant_grads[t] is None:
                    continue
                g_t = self.time_variant_grads[t][0]
                if g_t is None:
                    continue
                target = self.time_variant_params[t][0]   # phi_t = x̂_t (warm start)
                x0 = target
                if self.device_fn is not None:
                    dev = self.device_fn(t)
                    # Normally a no-op: the backbone places phi_t on the device
                    # the frame runs on (frame_state_residency), so there is
                    # nothing to move.  It only copies for a method that keeps
                    # its state on the host, and then it is blocking on purpose,
                    # because a plain (non-pinned) CPU tensor can still have a
                    # transfer in flight when the next frame's GPU work reuses
                    # the same memory, silently corrupting phi_t.
                    if str(x0.device) != str(dev):
                        x0 = x0.to(dev)
                    if str(g_t.device) != str(dev):
                        g_t = g_t.to(dev)
                rhs    = -(self.gamma / 2.0) * g_t
                matvec = lambda x, t=t: self.matvec_fn(t, x)
                delta  = self._cg(matvec, rhs)
                x_new  = x0 + delta
                if self.clamp is not None:
                    x_new = x_new.clamp(*self.clamp)
                # Device-to-device when phi_t is already resident, a host copy
                # only for the 'host' residency case.
                target.copy_(x_new if x_new.device == target.device
                             else x_new.to(target.device))

        return self.time_invariant_params, self.time_variant_params

    def _cg(self, matvec, rhs, eps=1e-12):
        x = torch.zeros_like(rhs)
        r = rhs.clone()
        p = r.clone()
        rs_old = torch.dot(r.reshape(-1), r.reshape(-1))
        for _ in range(self.n_iter):
            if self.tol > 0.0 and float(torch.sqrt(rs_old)) <= self.tol:
                break
            Ap    = matvec(p)
            denom = torch.dot(p.reshape(-1), Ap.reshape(-1))
            if torch.abs(denom) <= eps:
                break
            alpha  = rs_old / denom
            x      = x + alpha * p
            r      = r - alpha * Ap
            rs_new = torch.dot(r.reshape(-1), r.reshape(-1))
            if self.tol > 0.0 and float(torch.sqrt(rs_new)) <= self.tol:
                break
            p      = r + (rs_new / rs_old.clamp(min=eps)) * p
            rs_old = rs_new
        return x
