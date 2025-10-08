import torch

class TSDOptimizer:
    def __init__(self, time_invariant_params, time_variant_params, init_step_size=None):
        """
        Base optimizer for time-series inverse problems.

        :param time_invariant_params: List of parameters shared across all timesteps.
                                      Example: [x0] — the latent static image
        :param time_variant_params: List of parameter lists, one per timestep.
                                    Example: [[theta0], [theta1], ..., [thetaT-1]]
        """
        self.init_step_size = init_step_size
        self.time_invariant_params = time_invariant_params
        self.time_variant_params = time_variant_params
        self.T = len(time_variant_params)

        # Gradient buffers
        self.time_invariant_grads = [None] * len(time_invariant_params)
        self.time_variant_grads = [None] * self.T  # Each entry is a list of grads for that timestep

    def zero_grad(self, set_to_none: bool = True):
        if set_to_none:
            # lazy: no grad storage until next backward
            self.time_invariant_grads = [None] * len(self.time_invariant_params)
            self.time_variant_grads   = [None] * self.T
        else:
            # eager: keep storage and zero in-place
            for i, p in enumerate(self.time_invariant_params):
                g = self.time_invariant_grads[i]
                if g is None:
                    # allocate a zero buffer matching the param
                    self.time_invariant_grads[i] = torch.zeros_like(p, memory_format=torch.preserve_format)
                else:
                    g.zero_()

            for t in range(self.T):
                g = self.time_variant_grads[t]
                if g is None:
                    # if you have per-time params, use them; otherwise infer from a sample grad
                    ref = self.time_variant_params[t] if hasattr(self, "time_variant_params") else self.time_variant_grads[t-1]
                    if ref is None:
                        continue  # nothing to zero yet
                    self.time_variant_grads[t] = torch.zeros_like(ref, memory_format=torch.preserve_format)
                else:
                    g.zero_()

    def accumulate_grad(self, t, grads_invariant, grads_variant):
        """Accumulate gradients from timestep `t`."""
        for i, g in enumerate(grads_invariant):
            if self.time_invariant_grads[i] is None:
                self.time_invariant_grads[i] = g
            else:
                self.time_invariant_grads[i] += g  
        
        if self.time_variant_grads[t] is None:
            self.time_variant_grads[t] = grads_variant  
        else:
            self.time_variant_grads[t] += grads_variant

        # TODO: multiple time_variants

    def step(self):
        """
        Update parameters based on stored gradients.
        Must be implemented in subclass.
        """
        raise NotImplementedError("Subclasses must implement the step() method.")