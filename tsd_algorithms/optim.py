import copy
from abc import ABC, abstractmethod
from typing import Callable, NamedTuple

import numpy as np
import torch


def _is_tensor(x):
    return isinstance(x, torch.Tensor)


def _add_(dst, src):
    if _is_tensor(dst):
        dst.add_(src)
    else:
        dst += src


class StepContext(NamedTuple):
    """What the algorithm lends an optimizer for the duration of one step().

    Most update rules need nothing from it, they only read gradients and write
    parameters, so GDOptimizer and AdamOptimizer ignore it. A rule that has to
    evaluate the forward model, such as CGOptimizer's damped solve, reads the
    operator from here instead of capturing it at construction, so that no
    optimizer owns the physics between steps.

    Built by TSDAlgorithm._step_optimizer().
    """

    operator:   object                    # A, indexed per frame as operator[t]
    device_for: Callable[[int], object]   # maps a frame index to its device


# ---------------------------------------------------------------------------
# TSDOptimizer base
# ---------------------------------------------------------------------------

class TSDOptimizer(ABC):
    """Base optimizer for dynamic tomography solvers.

    Manages time-invariant parameters θ (shared across frames) and
    time-variant parameters {φ_t} (one set per frame).

    Subclasses implement step(ctx) and, if gradient accumulation differs from
    the default explicit-buffer approach, override accumulate_grad() and
    get_time_invariant_grads().

    step() takes a StepContext rather than the optimizer holding what it needs
    from construction onward. Anything an update rule needs from the algorithm
    is handed over for the duration of the call and not retained.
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

    def get_time_variant_grads(self):
        """Return the per-frame gradient lists. Autograd-based subclasses read
        p.grad instead. Mirror of get_time_invariant_grads so both parameter
        slots expose the same seam to the multi-GPU engine."""
        return self.time_variant_grads

    def set_time_variant_grads(self, t, grads_list):
        """Install externally supplied gradients for frame t's parameters, used
        by the multi-GPU engine when it folds a worker block's per-frame grads
        into the main process. Autograd-based subclasses write p.grad instead."""
        self.time_variant_grads[t] = list(grads_list)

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

    def state_dict(self):
        """Internal state carried between steps, None when there is none (GD, CG)."""
        return None

    def load_state_dict(self, state):
        del state

    @abstractmethod
    def step(self, ctx=None):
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

    def step(self, ctx=None):
        del ctx   # a plain gradient step needs nothing from the algorithm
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

    def __init__(self, time_invariant_params: list, adam, time_variant_params=()):
        super().__init__(time_invariant_params=time_invariant_params,
                         time_variant_params=time_variant_params)
        self._adam = adam

    @classmethod
    def from_optimizer(cls, opt):
        """Build from any torch.optim.Optimizer by extracting param_groups.

        Every param is treated as time-invariant. A method with learnable
        per-frame parameters constructs AdamOptimizer directly and passes
        time_variant_params, with the same param_groups still holding both.
        """
        params = [p for group in opt.param_groups for p in group['params']]
        return cls(params, opt)

    def get_time_invariant_grads(self):
        return [p.grad for p in self.time_invariant_params]

    def get_time_variant_grads(self):
        return [[p.grad for p in p_list] for p_list in self.time_variant_params]

    def set_time_variant_grads(self, t, grads_list):
        for p, g in zip(self.time_variant_params[t], grads_list):
            if g is None:
                continue
            g = g if _is_tensor(g) else torch.as_tensor(g, dtype=p.dtype, device=p.device)
            if p.grad is None:
                p.grad = g.clone()
            else:
                p.grad.add_(g)

    def zero_grad(self, set_to_none=True):
        self._adam.zero_grad(set_to_none=set_to_none)
        self.time_invariant_grads = [None] * len(self.time_invariant_params)
        self.time_variant_grads   = [None] * self.T

    def accumulate_grad(self, t, grads_invariant, grads_variant):
        # Autograd accumulates p.grad from backward(). Additional gradient
        # terms that do not come from autograd (e.g. R_theta, or a variant
        # regularizer on phi_t) are added directly to p.grad here, the same
        # way for both parameter slots.
        for p, g in zip(self.time_invariant_params, grads_invariant):
            if g is None:
                continue
            if p.grad is None:
                p.grad = (g.clone() if _is_tensor(g)
                          else torch.as_tensor(g, dtype=p.dtype, device=p.device))
            else:
                p.grad.add_(g)

        if not grads_variant:
            return
        for p, g in zip(self.time_variant_params[t], grads_variant):
            if g is None:
                continue
            if p.grad is None:
                p.grad = (g.clone() if _is_tensor(g)
                          else torch.as_tensor(g, dtype=p.dtype, device=p.device))
            else:
                p.grad.add_(g)

    def state_dict(self):
        # On the host, so it can be written to disk and pickled to a spawned
        # worker.  load_state_dict moves it back onto each parameter's device.
        sd = self._adam.state_dict()
        sd['state'] = {k: {n: v.detach().cpu() if _is_tensor(v) else v
                           for n, v in s.items()}
                       for k, s in sd['state'].items()}
        return sd

    def load_state_dict(self, state):
        # A state sent to a spawned worker arrives in shared memory, and Adam
        # keeps the step counters it is given and increments them in place, so
        # without a copy every rank would advance the same counters.
        self._adam.load_state_dict(copy.deepcopy(state))

    def step(self, ctx=None):
        del ctx   # the wrapped torch optimizer needs nothing from the algorithm
        self._adam.step()
        return self.time_invariant_params, self.time_variant_params


class CGOptimizer(TSDOptimizer):
    """Per-frame conjugate gradient solver for diffusion-based methods (DDS).

    The per-frame parameter phi_t = time_variant_params[t][0] holds the clean
    proxy x̂^(0|τ) on entry (written by prior_map).  Given the RAW likelihood
    gradient g_t = A_t^T(A_t x_t - y_t) in time_variant_grads[t][0], it solves
        (I + γ A_t^T A_t) δ_t = -γ g_t
    and writes the corrected x̃_t = x̂_t + δ_t back into phi_t in place.

    Raw means unscaled.  An algorithm driving this optimizer must hand over
    A_t^T(A_t x_t - y_t) itself, which TSDAlgorithm does when its grad_scale
    returns 1.0.  The 2/B mean-loss factor that a gradient-descent rule
    expects is not part of this proximal formula, and leaving it in would
    force both sides of the solve to agree on cancelling it back out.

    A_t arrives in the StepContext at every step rather than being captured at
    construction, so this optimizer holds no operator between steps.
    """

    def __init__(self, time_variant_params, gamma, n_iter=10, tol=0.0,
                 clamp=None):
        super().__init__(time_invariant_params=[], time_variant_params=time_variant_params)
        self.gamma  = float(gamma)
        self.n_iter = int(n_iter)
        self.tol    = float(tol)
        self.clamp  = clamp

    def step(self, ctx=None):
        if ctx is None:
            raise ValueError(
                "CGOptimizer.step needs a StepContext carrying the forward "
                "operator. TSDAlgorithm supplies one in _step_optimizer().")
        with torch.no_grad():
            for t in range(self.T):
                if self.time_variant_grads[t] is None:
                    continue
                g_t = self.time_variant_grads[t][0]
                if g_t is None:
                    continue
                target = self.time_variant_params[t][0]   # phi_t = x̂_t (warm start)
                x0  = target
                dev = ctx.device_for(t)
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
                A_t    = ctx.operator[t]
                rhs    = -self.gamma * g_t
                matvec = lambda x, A_t=A_t: x + self.gamma * A_t.T(A_t(x))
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
