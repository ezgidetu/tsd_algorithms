# Source: https://imwip.readthedocs.io/en/latest/notebooks/basic_dynamic_CT_rigid_motion.html

import tomosipo as ts
import torch
import math
import tqdm
import numpy as np
from imwip import diff, split_barzilai_borwein
from tsd_algorithms.algorithm_base import dCTAlgorithm
    
def mirt(A, y, M, init_params, callback=None):
    """
    Motion-compensated Iterative Reconstruction Technique (MIRT) algorithm.

    Parameters
    ----------
    A : Operator
        The forward operator (e.g., tomosipo dynamic operator).
    y : np.ndarray
        The projection data.
    M : callable
        A function that returns a motion operator for given parameters.
    x0 : np.ndarray
        Initial guess for the reconstruction.
    trans0 : list
        Initial translation parameters.
    rot0 : list
        Initial rotation parameters.
    callback : callable, optional
        Callback function to monitor the optimization.

    Returns
    -------
    x : np.ndarray
        The reconstructed volume.
    (rot, trans) : tuple
        Optimized motion parameters (rotation and translation).
    """
    x0 = init_params.get("x0")  # Extract initial guess
    rot0 = init_params.get("rot0")  # Extract lambda
    trans0 = init_params.get("trans0")  # Extract number of iterations
    
    # Objective function
    def f(x, rotation, translation):
        res = 0
        num_subscan = A.scan_geometry.num_subscan
        projections_per_subscan = len(y) // num_subscan

        for i in range(num_subscan):
            y_i = y[i * projections_per_subscan:(i + 1) * projections_per_subscan]
            res += A[i]( (rotation[i], translation[i]) @ x) - y_i
        return 0.5 * np.dot(res, res)

    # Gradient of objective function
    def grad_f(x, rotation, translation):
        grad_x = 0
        grad_rot = []
        grad_trans = []

        num_subscan = A.scan_geometry.num_subscan
        projections_per_subscan = len(y) // num_subscan

        for i in range(num_subscan):
            y_i = y[i * projections_per_subscan:(i + 1) * projections_per_subscan]

            # Residual and backprojection for timestep i
            ATres = A[i].T(A[i](M(rotation[i], translation[i]) @ x) - y_i)

            # Compute gradients with respect to motion parameters for timestep i
            dMx_rot, dMx_trans = M(rotation[i], translation[i]).diff(x, to=["rotation", "translation"])
            grad_rot.append(dMx_rot.T @ ATres)
            grad_trans.append(dMx_trans.T @ ATres)

            # Accumulate gradient with respect to x
            grad_x += M(rotation[i], translation[i]).T @ ATres

        return grad_x, grad_rot, grad_trans

    # Split Barzilai-Borwein solver
    def imwip_split_barzilai_borwein(grad_f, x0, bounds=((0, 1), None, None), max_iter=150, verbose=False, callback=None):
        x, rot, trans = split_barzilai_borwein(
            grad_f,
            x0=x0,
            bounds=bounds,
            max_iter=max_iter,
            verbose=verbose,
            callback=callback
        )
        return x, rot, trans

    # Default callback
    if callback is None:
        callback = lambda x, rot, trans: print(f"Rotation: {rot}, Translation: {trans}")

    init_params = (x0, rot0, trans0)
    x, rot, trans = dCTAlgorithm(A, y, grad_f, f, imwip_split_barzilai_borwein, init_params).solve()

    return x, (rot, trans)
