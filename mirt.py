import numpy as np
import yaml
import imwip

from types import SimpleNamespace
from tsd_algorithms.optim import TSDOptimizer
from tsd_algorithms.algo import TSDAlgorithm 

def load_config(path): # TODO: will go to utils.py
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return SimpleNamespace(**cfg)

def mirt(A, y, M, config_path, x_gt=None, solver=None):
    """Implements MOTION-COMPENSATED ITERATIVE RECONSTRUCTION TECHNIQUE (MIRT) using: Nguyen et al., 2024

    :param A: `tomosipo.DynamicOperator`
        Dynamic projection operator
    :param y: `torch.Tensor`
        Time series of projection data
    :param M: callable
        A function that takes a group of motion parameters (e.g., scales)
        and returns a `pylops.VStack` object composed of frame-wise warping operators
        (e.g., `imwip.AffineWarpingOperator2D`).      
    :param config_path: str
         Path to configuration YAML
    :param x_gt: `torch.Tensor` or None (optional)
         Ground truth dynamic volume for evaluation (optional)
    :param solver: Solver or None (optional)
         If `solver` is None, create one from scratch; otherwise resume training/
        evaluation on the provided solver instance.
    
    :returns:
      - If solver was None:  (recon_images, avg_psnr, avg_ssim), solver
      - If solver was passed: recon_images, avg_psnr, avg_ssim        
    """    
    opt = load_config(config_path)
    opt.device = "cpu"
    
    new_solver = solver is None
    if new_solver:
        solver = MIRTAlgorithm(A, y, M, opt)

    if not opt.istest:
        recon, out = solver.fit(opt.n_iter)
    else:
        recon, out = solver.evaluate(x_gt=x_gt, metric_fn=getattr(opt, "metric_fn", None))
    return (recon, out, solver) if new_solver else (recon, out)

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

        print("||x||:", np.linalg.norm(self.time_invariant_params[0]),
            "params:", [p.copy() for p in self.time_variant_params])

class MIRTAlgorithm(TSDAlgorithm):    
    def __init__(self, A, y, M_fn, config):              
        self.shape = tuple(A.domain_shape[1:])
        self.N = int(np.prod(self.shape))
        self.M_fn = M_fn

        # Optimization variables
        self.x = np.zeros(self.N, dtype=np.float32)
        self.motion_params = np.zeros((A.num_bins, sum(s > 1 for s in self.shape)), dtype=np.float32)

        optimizer = SimpleGDOptimizer(
            time_invariant_params=[self.x],
            time_variant_params=[[self.motion_params[t]] for t in range(A.num_bins)],
            learning_rate_inv=getattr(config, "lr_inv", 1e-2),
            learning_rate_var=getattr(config, "lr_var", 1e-5),
        )
        super().__init__(A, y, optimizer, None, config, opt_vars={"x": self.x, "motion_params": self.motion_params})

    def generate_xt(self, t, requires_grad=False):
        M_t = self.M_fn(self.motion_params).ops[t]
        xt = np.asarray(M_t @ self.x, dtype=np.float32).reshape(self.shape) # TODO: no need to reshape
        return xt

    def backward_downstream_grad(self, x_t, grad_x_t, t):     
        # TODO: Change: temporarily forcing dtype=np.float32  everywhere to ensure cpu running
        M_t = self.M_fn(self.motion_params).ops[t]
        gx = np.asarray(grad_x_t, dtype=np.float32).ravel()

        grad_x0 = np.asarray(M_t.T @ gx, dtype=np.float32)
        dMx_param = imwip.diff(M_t, self.x, to=["trans"])[0] # TODO: "to" will be passed
        dMx_param = np.asarray(dMx_param, dtype=np.float32)
        grad_param = np.asarray(dMx_param.T @ gx, dtype=np.float32)

        self.optimizer.accumulate_grad(t, [grad_x0], [grad_param])        

    def set_eval_mode(self):
        pass

    def evaluate(self, x_gt=None, metric_fn=None):
        recon, _ = super().evaluate(x_gt=x_gt, metric_fn=metric_fn)
        return self.x.copy(), self.motion_params.copy()    
















#legacy: Split BB Optimizer
'''
class SplitBarzilaiBorweinOptimizer(TSDOptimizer):
    def __init__(self, time_invariant_params, time_variant_params, init_step_size=None):
        super().__init__(time_invariant_params, time_variant_params, init_step_size)

        self.step_size_invariant = self.init_step_size
        self.step_size_variant = self.init_step_size

        # Track full previous state
        self.prev_invariant_params = [np.copy(p) for p in self.time_invariant_params]
        self.prev_invariant_grads = [None] * len(self.time_invariant_params)

        self.prev_variant_params = [
            [np.copy(p) for p in pt] for pt in self.time_variant_params
        ]
        self.prev_variant_grads = [None] * self.T

        self._initialized = False

    def _bb_step_size(self, numerator, denominator, fallback):
        denom = denominator + 1e-8
        return fallback if denom == 0 else abs(numerator / denom)

    def step(self):
        # Initialization 
        if not self._initialized:
            g_flat = np.concatenate([g.ravel() for g in self.time_invariant_grads])
            self.step_size_invariant = 1.0 / (np.linalg.norm(g_flat) + 1e-8)

            batch_ts = [t for t, g in enumerate(self.time_variant_grads) if g is not None]
            if batch_ts:
                g_flat = np.concatenate([g.ravel() for t in batch_ts for g in self.time_variant_grads[t]])
                self.step_size_variant = 1.0 / (np.linalg.norm(g_flat) + 1e-8)

            self._initialized = True

        #  Time-invariant update 
        grads = self.time_invariant_grads
        prev_grads = self.prev_invariant_grads
        if all(g is not None and pg is not None for g, pg in zip(grads, prev_grads)):
            dg = [g - pg for g, pg in zip(grads, prev_grads)]
            dp = [p - pp for p, pp in zip(self.time_invariant_params, self.prev_invariant_params)]

            num = sum(np.dot(dg_i.ravel(), dp_i.ravel()) for dg_i, dp_i in zip(dg, dp))
            denom = sum(np.dot(dg_i.ravel(), dg_i.ravel()) for dg_i in dg) + 1e-8
            self.step_size_invariant = abs(num / denom)

        for i, (p, g) in enumerate(zip(self.time_invariant_params, grads)):
            p -= self.step_size_invariant * g
            self.prev_invariant_params[i] = np.copy(p)
            self.prev_invariant_grads[i] = np.copy(g)

        #  Time-variant update (p_t, motion params) 
        batch_ts = [t for t, g in enumerate(self.time_variant_grads) if g is not None]
        eligible_ts = [
            t for t in batch_ts
            if self.prev_variant_grads[t] is not None and self.prev_variant_params[t] is not None
        ]        
        if eligible_ts:
            num, denom = 0.0, 1e-8        
                
            for t in eligible_ts:
                grads_t = self.time_variant_grads[t]
                prev_grads_t = self.prev_variant_grads[t]
                params_t = self.time_variant_params[t]
                prev_params_t = self.prev_variant_params[t]

                for g, pg, p, pp in zip(grads_t, prev_grads_t, params_t, prev_params_t):
                    dg = g - pg
                    dp = p - pp
                    num += np.dot(dg.ravel(), dp.ravel())
                    denom += np.dot(dg.ravel(), dg.ravel())

            self.step_size_variant = abs(num / denom)

            #  Apply update to current batch 
            for t in batch_ts:
                grads_t = self.time_variant_grads[t]
                for i, (p, g) in enumerate(zip(self.time_variant_params[t], grads_t)):
                    p -= self.step_size_variant * g
                    self.prev_variant_params[t][i] = np.copy(p)
                self.prev_variant_grads[t] = [np.copy(g) for g in grads_t]

'''