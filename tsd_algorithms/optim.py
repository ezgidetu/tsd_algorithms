import copy
from abc import ABC, abstractmethod
from typing import Callable, NamedTuple

import torch


def _is_tensor(x):
    return isinstance(x, torch.Tensor)


def _add_grad(total, g):
    """Return total + g, starting from a copy of g when total is None."""
    if g is None:
        return total
    if total is None:
        return g.clone()
    total += g
    return total

def _dot(a, b):
    return torch.dot(a.reshape(-1), b.reshape(-1))

def _add_to_grad(p, g):
    """Add g to p.grad."""
    if g is None:
        return
    g = g.to(device=p.device, dtype=p.dtype)
    if p.grad is None:
        p.grad = g.clone()
    else:
        p.grad.add_(g)


class StepContext(NamedTuple):
    """What the algorithm hands an optimizer for one call of step().

    GDOptimizer and AdamOptimizer only read gradients and write parameters, so
    they ignore it. CGOptimizer applies the forward operator inside its solve
    and reads it from here, so no optimizer holds the operator between steps.

    operator: the dynamic forward operator A, with A[t] the operator of frame t
    device_for: maps a frame index to the device that frame runs on
    """

    operator:   object
    device_for: Callable[[int], object]


class TSDOptimizer(ABC):
    """Base optimizer for dynamic tomography solvers.

    Holds the time invariant parameters θ, shared by all frames, and the time
    variant parameters φ_t, one list per frame.

    By default gradients are summed into time_invariant_grads and
    time_variant_grads. A subclass that keeps them in p.grad instead, like
    AdamOptimizer, overrides accumulate_grad, zero_grad and the get and set
    methods for the gradients. Every subclass implements step(ctx).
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
        """Return the per frame gradient lists. Autograd based subclasses return p.grad instead."""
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
        """Add frame t's gradients to the stored ones."""
        for i, g in enumerate(grads_invariant):
            self.time_invariant_grads[i] = _add_grad(self.time_invariant_grads[i], g)

        if not grads_variant:
            return
        if self.time_variant_grads[t] is None:
            self.time_variant_grads[t] = [None] * len(grads_variant)
        grads_t = self.time_variant_grads[t]
        for j, g in enumerate(grads_variant):
            grads_t[j] = _add_grad(grads_t[j], g)

    def state_dict(self):
        """Internal state carried between steps, None when there is none (GD, CG)."""
        return None

    def load_state_dict(self, state):
        del state

    @abstractmethod
    def step(self, ctx=None):
        raise NotImplementedError


class GDOptimizer(TSDOptimizer):
    """Gradient descent with separate step sizes for invariant and variant params."""

    def __init__(self, time_invariant_params, time_variant_params,
                 learning_rate_inv=1e-2, learning_rate_var=1e-2):
        super().__init__(time_invariant_params, time_variant_params)
        self.lrinv = float(learning_rate_inv)
        self.lrvar = float(learning_rate_var)

    def step(self, ctx=None):
        del ctx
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
        """Wrap any torch.optim.Optimizer, treating all its parameters as time
        invariant. For learnable per frame parameters, call AdamOptimizer
        directly and pass them as time_variant_params."""

        params = [p for group in opt.param_groups for p in group['params']]
        return cls(params, opt)

    def get_time_invariant_grads(self):
        return [p.grad for p in self.time_invariant_params]

    def get_time_variant_grads(self):
        return [[p.grad for p in p_list] for p_list in self.time_variant_params]

    def set_time_variant_grads(self, t, grads_list):
        for p, g in zip(self.time_variant_params[t], grads_list):
            _add_to_grad(p, g)

    def zero_grad(self, set_to_none=True):
        self._adam.zero_grad(set_to_none=set_to_none)
        self.time_invariant_grads = [None] * len(self.time_invariant_params)
        self.time_variant_grads   = [None] * self.T

    def accumulate_grad(self, t, grads_invariant, grads_variant):
        # backward() already accumulates into p.grad. Terms that do not come
        # from autograd, such as the gradient of R_theta or of a variant
        # regularizer on phi_t, are added to p.grad here.
        for p, g in zip(self.time_invariant_params, grads_invariant):
            _add_to_grad(p, g)
        if not grads_variant:
            return
        for p, g in zip(self.time_variant_params[t], grads_variant):
            _add_to_grad(p, g)

    def state_dict(self):
        # On the host, so it can be saved to disk or sent to a worker.
        state = self._adam.state_dict()
        state['state'] = {k: {name: v.detach().cpu() if _is_tensor(v) else v
                              for name, v in s.items()}
                          for k, s in state['state'].items()}
        return state

    def load_state_dict(self, state):
        # A copy, because a worker receives the state in shared memory and Adam
        # increments its step counters in place.
        self._adam.load_state_dict(copy.deepcopy(state))

    def step(self, ctx=None):
        del ctx
        self._adam.step()
        return self.time_invariant_params, self.time_variant_params

class CGOptimizer(TSDOptimizer):
    """Per frame conjugate gradient solver.

    On entry phi_t = time_variant_params[t][0] holds x̂_t and
    time_variant_grads[t][0] holds g_t = A_tᵀ(A_t x̂_t - y_t). It solves
        (I + gamma A_tᵀ A_t) δ_t = -gamma g_t
    with n_iter CG iterations and writes x̂_t + δ_t back into phi_t.
    g_t must be exactly A_tᵀ(A_t x̂_t - y_t), without the factor of grad_scale,
    because the solve applies A_tᵀ A_t itself with the same gamma.

    gamma   weight of the data term in the solve
    n_iter  maximum number of CG iterations
    tol     stop early once the residual norm falls below tol, 0 never stops early
    clamp   optional (min, max) applied to the result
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
            raise ValueError("CGOptimizer.step needs a StepContext with the forward operator.")
        with torch.no_grad():
            for t in range(self.T):
                grads = self.time_variant_grads[t]
                if not grads or grads[0] is None:
                    continue
                phi_t = self.time_variant_params[t][0]
                dev = ctx.device_for(t)
                # Copies only with 'host' residency and they must stay blocking.
                x_new = phi_t.to(dev) + self._cg(ctx.operator[t], -self.gamma * grads[0].to(dev))
                if self.clamp is not None:
                    x_new = x_new.clamp(*self.clamp)
                phi_t.copy_(x_new)
        return self.time_invariant_params, self.time_variant_params

    def _cg(self, A_t, rhs, eps=1e-12):
        """Solve (I + gamma A_tᵀ A_t) x = rhs with at most n_iter CG iterations."""
        x = torch.zeros_like(rhs)
        r = rhs.clone()
        p = r.clone()
        rs_old = _dot(r, r)
        for _ in range(self.n_iter):
            if self.tol > 0.0 and float(torch.sqrt(rs_old)) <= self.tol:
                break
            Ap    = p + self.gamma * A_t.T(A_t(p))
            denom = _dot(p, Ap)
            if torch.abs(denom) <= eps:
                break
            alpha  = rs_old / denom
            x      = x + alpha * p
            r      = r - alpha * Ap
            rs_new = _dot(r, r)
            p      = r + (rs_new / rs_old.clamp(min=eps)) * p
            rs_old = rs_new
        return x