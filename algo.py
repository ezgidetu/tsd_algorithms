from abc import ABC, abstractmethod
import torch

class TSDAlgorithm(ABC):
    def __init__(self, A, y, optimizer, loss_fn, config,
                 *, uses_optimizer: bool | None = None, algorithm_mode: str | None = None):
        self.A = A              # tsd.dynamicoperator
        self.y = y              # measurements
        self.T = A.num_bins
        self.config = config    # configs specific to the algorithm
        self.device = config.device
        self.B = config.batch_size
        self.optimizer = optimizer
        self.loss_fn = loss_fn        
        self.loss_history = [] 
        self.algorithm_mode = algorithm_mode or ('optimization' if optimizer is not None else 'sampler')
        self.uses_optimizer = bool(optimizer is not None) if uses_optimizer is None else bool(uses_optimizer)        

    # ---------- subclass hooks ----------
    @abstractmethod
    def generate_xt(self, t, requires_grad: bool = False):
        """
        Subclass defines how to generate x_t (sampling from or applying a model, through a motion operator, etc.).
        Must be differentiable if user wants gradients to flow back.
        """
        raise NotImplementedError("Subclasses must implement the generate_xt() method.")

    @abstractmethod
    def set_eval_mode(self):
        """
        Put networks (if any) into eval() mode. No-op if not applicable.
        """
        raise NotImplementedError("Subclasses must implement the set_eval_mode() method.")

    # ---------- utilities that can be overridden by subclass ----------

    def update_frame(self, t: int, step_num: int):
        """
        One per-frame step (default = optimization-style):
          1) x_t = generate_xt(t, requires_grad=True)
          2) pred_t, grad_x_t = backward_upstream_grad(x_t, t)
          3) backward_downstream_grad(x_t, grad_x_t, t)  # pushes data-grad into params
          4) return data loss for logging
        Sampler-style subclasses override this to do prior-transition + data-consistency explicitly.
        """
        x_t = self.generate_xt(t, requires_grad=True)
        pred_t, grad_x_t = self.backward_upstream_grad(x_t, t)
        self.backward_downstream_grad(x_t, grad_x_t, t)
        return self.data_loss(pred_t, t)

    def update_batch(self, t_indices: torch.Tensor, step_num: int):
        """
        Default: loop update_frame over indices.
        Spatiotemporal subclasses override to process all t in one forward/backward.
        """
        total = 0.0
        for t in t_indices.tolist():
            total += float(self.update_frame(int(t), step_num))
        return total / max(1, len(t_indices))

    def backward_downstream_grad(self, x_t, grad_x_t, t: int):
        """
        Push the upstream gradient into parameters through x_t.
        Override for custom/implicit differentiation; default is plain backprop.
        (Sampler-style algorithms won’t call this because they override update_frame.)
        """
        x_t.backward(grad_x_t, retain_graph=False)

    def backward_upstream_grad(self, x_t, t: int):
        """
        Default quadratic data fidelity:
            pred_t = A_t(x_t)
            grad_x_t = (2/B) * A_t^T(pred_t - y_t)
        Override for Poisson/robust models as needed.
        """
        A_t = self.A[int(t)]
        y_t = self.y[..., int(t)]
        with torch.no_grad():
            pred_t = A_t(x_t)
            residual = pred_t - y_t
            grad_x_t = (2.0 / self.B) * A_t.T(residual)
        return pred_t, grad_x_t

    def data_loss(self, pred_t, t: int):
        return self.loss_fn(pred_t.unsqueeze(0), self.y[..., t].unsqueeze(0)).detach()
    
    # ---------- drivers ----------
    def run(self, num_steps: int):
        for step in range(num_steps):
            avg_loss = self.step(step)
            #if avg_loss < 0.005:  # TODO: here for testing purpose, will be removed 
            #    print(f"Early stopping at step {step} with loss {avg_loss:.6f}")
            #    break

    def fit(self, num_steps: int):
        """Alias for run(); kept for optimization-style algorithms."""
        return self.run(num_steps)

    def sample(self, num_passes: int):
        """Alias for run(); kept for sampling algorithms."""
        return self.run(num_passes)
                
    def _select_indices(self):
        if getattr(self.config, "is_batch_consistent_stepping", False):
            anchor = torch.randint(0, self.T, (1,)).item()
            start = min(anchor, self.T - self.B)
            return torch.arange(start, min(start + self.B, self.T), device=self.device)
        else:
            return torch.randint(0, self.T, (self.B,), device=self.device)

    def step(self, step_num: int):
        t_idx = self._select_indices()
        if self.uses_optimizer and self.optimizer is not None:
            self.optimizer.zero_grad(set_to_none=True)
        avg_loss = float(self.update_batch(t_idx, step_num))
        if self.uses_optimizer and self.optimizer is not None:
            self.optimizer.step()
        self.loss_history.append(avg_loss)
        self.log_status(step_num, avg_loss)
        return avg_loss

    @torch.no_grad()
    def evaluate(self, x_gt=None, metric_fn=None):
        from tomosipo_dynamic.utils import move_time_to_last
        from tomosipo_dynamic.DynamicData import dynamic_data, is_dynamic_data
        self.set_eval_mode()

        # Case 1: x_gt is DynamicData → return DynamicData
        if is_dynamic_data(x_gt):
            recon_dyn = dynamic_data(
                geometry=x_gt.geometry,
                frame_fn=lambda t: self.generate_xt(t, requires_grad=False).cpu().numpy()
            )
            if metric_fn is not None:
                return metric_fn(recon_dyn, x_gt, T=self.T)
            return recon_dyn, None, None

        # Case 2: materialized reconstruction
        recon_T_first = torch.stack(
            [self.generate_xt(t, requires_grad=False) for t in range(self.T)],
            dim=0
        )
        recon = move_time_to_last(recon_T_first, time_dim=0)

        if x_gt is None:
            print("Ground truth not provided. Skipping metric computation.")
            return recon, None, None

        if metric_fn is not None:
            return metric_fn(recon, x_gt, T=self.T)

        return recon, None, None

    def log_status(self, step, loss):
        if step % getattr(self.config, "save_period", 20) == 0:
            tag = {"optimization": "Iter", "sampler": "Pass"}.get(self.algorithm_mode, "Step")
            print(f"[{tag} {step}] Loss: {loss:.4f}")
