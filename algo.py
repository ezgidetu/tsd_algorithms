from abc import ABC, abstractmethod
from typing import Sequence
from contextlib import nullcontext
import numpy as np
import torch
from tomosipo_dynamic.DynamicData import dynamic_data, is_dynamic_data

class TSDAlgorithm(ABC):
    def __init__(self, A, y, optimizer, loss_fn, config, opt_vars=None,
                 *, uses_optimizer: bool | None = None, algorithm_mode: str | None = None):
        self.A = A              # tsd.dynamicoperator
        self.y = y              # projections: torch.Tensor or np.ndarray        
        self.T = A.num_bins
        self.config = config    # configs specific to the algorithm
        self.device = getattr(config, "device", torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        self.B = getattr(config, "batch_size", A.num_bins)
        self.optimizer = optimizer
        self._opt_vars = opt_vars or {}
        self.loss_fn = loss_fn        
        self.loss_history = [] 
        self.algorithm_mode = algorithm_mode or ('optimization' if optimizer is not None else 'sampler')
        self.uses_optimizer = bool(optimizer is not None) if uses_optimizer is None else bool(uses_optimizer)        
        
        if isinstance(self.y, torch.Tensor):
            self.y = self.y.to(self.device)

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

    def update_batch(self, t_indices: Sequence[int] | torch.Tensor, step_num: int):
        """
        Default: loop update_frame over indices.
        Subclasses can override to vectorize or parallelize over t.
        """
        if isinstance(t_indices, torch.Tensor):
            t_list = t_indices.tolist()
        else:
            t_list = list(np.asarray(t_indices).tolist())
        total = 0.0
        for t in t_list:
            total += float(self.update_frame(int(t), step_num))
        return total / max(1, len(t_list))

    def backward_downstream_grad(self, x_t, grad_x_t, t: int):
        """
        Default: plain backprop for torch backend.
        NumPy backend should override this (no autograd).
        """
        if not isinstance(self.y, torch.Tensor):
            raise RuntimeError("Gradients not available in NumPy backend; override backward_downstream_grad().")
        x_t.backward(grad_x_t, retain_graph=False)

    def backward_upstream_grad(self, x_t, t: int):
        """
        Default quadratic data fidelity:
            pred_t = A_t(x_t)
            grad_x_t = (2/B) * A_t^T(pred_t - y_t)
        Override for Poisson/robust models as needed.
        """
        A_t = self.A[t]
        y_t = self.y[t]
        torch_backend = isinstance(self.y, torch.Tensor)
        ctx = torch.no_grad() if torch_backend else nullcontext()
        
        with ctx:
            pred_t = A_t(x_t)
            residual = pred_t - y_t
            grad_x_t = (2.0 / self.B) * A_t.T(residual)
        return pred_t, grad_x_t
        
        
    def data_loss(self, pred_t, t: int):
        if isinstance(self.y, torch.Tensor):
            return self.loss_fn(pred_t.unsqueeze(0), self.y[t].unsqueeze(0)).detach()
        diff = pred_t - self.y[t]
        return float(np.mean(diff * diff, dtype=np.float64))
    
    # ---------- drivers ----------
    def get_opt_vars(self):
        return self._opt_vars
    
    def get_x_dyn(self):
        def frame_fn(t):
            return self.generate_xt(t, requires_grad=False)
        return dynamic_data(
            geometry=self.A.time_stacked_volume_geometry,
            frame_fn=frame_fn,
        )

    def run(self, num_steps: int):
        for step in range(num_steps):
            avg_loss = self.step(step)
            #if avg_loss < 0.005:  # TODO: here for testing purpose, will be removed 
            #    print(f"Early stopping at step {step} with loss {avg_loss:.6f}")
            #    break
        return self.get_x_dyn(), self.get_opt_vars()


    def fit(self, num_steps: int):
        """Alias for run(); kept for optimization-style algorithms."""
        return self.run(num_steps)

    def sample(self, num_passes: int):
        """Alias for run(); kept for sampling algorithms."""
        return self.run(num_passes)
                
    def _select_indices(self):
        torch_backend = isinstance(self.y, torch.Tensor)
        is_batch_consistent = getattr(self.config, "is_batch_consistent_stepping", False)        

        if is_batch_consistent:
            if torch_backend:
                anchor = torch.randint(0, self.T, (1,), device=self.device).item()
                start = min(anchor, self.T - self.B)
                return torch.arange(start, min(start + self.B, self.T), device=self.device)
            anchor = int(np.random.randint(0, self.T))
            start = min(anchor, self.T - self.B)
            return np.arange(start, min(start + self.B, self.T))

        return (torch.randint(0, self.T, (self.B,), device=self.device)
                if torch_backend else np.random.randint(0, self.T, size=(self.B,)))

    def step(self, step_num: int):
        t_idx = self._select_indices()
        opt = self.optimizer if (self.uses_optimizer and self.optimizer is not None) else None

        # External solver owns the step:
        if opt is not None:
            run_fn = getattr(opt, "run", None)
            if callable(run_fn):
                try:
                    avg_loss = float(run_fn(self, step_num, t_idx))
                    self.loss_history.append(avg_loss)
                    self.log_status(step_num, avg_loss)
                    return avg_loss
                except (NotImplementedError, TypeError, AttributeError):
                    # Fall through to the classic path
                    pass

        if opt and hasattr(opt, "zero_grad"):
            try:
                opt.zero_grad(set_to_none=True)   
            except TypeError:
                opt.zero_grad()

        avg_loss = float(self.update_batch(t_idx, step_num))

        if opt and hasattr(opt, "step"):
            opt.step()

        self.loss_history.append(avg_loss)
        self.log_status(step_num, avg_loss)
        return avg_loss

    @torch.no_grad()
    def evaluate(self, x_gt=None, metric_fn=None):       

        self.set_eval_mode()
        torch_backend = isinstance(self.y, torch.Tensor)

        # Case 1: x_gt is DynamicData → return DynamicData
        if is_dynamic_data(x_gt):
            def frame_fn(t):
                xt = self.generate_xt(t, requires_grad=False)
                return xt.detach().cpu().numpy() if torch_backend else xt
            recon_dyn = dynamic_data(geometry=x_gt.geometry, frame_fn=frame_fn)
            return metric_fn(recon_dyn, x_gt, T=self.T) if metric_fn else (recon_dyn, None, None)

        # Case 2: materialized reconstruction
        frames = [self.generate_xt(t, requires_grad=False) for t in range(self.T)]
        if torch_backend:
            recon = torch.stack(frames, dim=0)
        else:
            recon = np.stack(frames, axis=0)

        if x_gt is None:
            print("Ground truth not provided. Skipping metric computation.")
            return recon, None, None

        return metric_fn(recon, x_gt, T=self.T) if metric_fn else (recon, None, None)

    def log_status(self, step, loss):
        if step % getattr(self.config, "save_period", 20) == 0:
            tag = {"optimization": "Iter", "sampler": "Pass"}.get(self.algorithm_mode, "Step")
            print(f"[{tag} {step}] Loss: {loss:.4f}")
