import tomosipo as ts
import torch
import math
import tqdm
import numpy as np
from tsd_algorithms.algorithm_base import dCTAlgorithm
from ts_algorithms import fbp, sirt, tv_min2d, fdk, nag_ls
 
def tvmin(A, y, init_params, hyper_params):
    lam = hyper_params.get("lam")  # Extract lambda
    num_iterations = hyper_params.get("num_iterations")  # Extract number of iterations
    binning_factor = hyper_params.get("binning_factor")  # Extract binning factor

    num_subscan = A.scan_geometry.num_subscan
    projections_per_subscan = len(y) // num_subscan
    movie = []
    for i in range(num_subscan):
        y_i = y[i * projections_per_subscan:(i + 1) * projections_per_subscan]
        A_i = ts.operator(A.volume_geometry, A.scan_geometry.projection_geometries[i])
        assert torch.prod(torch.tensor(y_i.shape)) == torch.prod(torch.tensor(A_i.range_shape)),\
            "Total number of elements must match for reshaping."
        x_i = tv_min2d(A_i, y_i.reshape(A_i.range_shape), lam, num_iterations=num_iterations)
        movie.append(x_i.ravel())
    movie_to_return = torch.cat(movie)
    return movie_to_return
'''

def tvmin(A, y, init_params, hyper_params):
    lam = hyper_params.get("lam")  # Extract lambda
    num_iterations = hyper_params.get("num_iterations")  # Extract number of iterations
    binning_factor = hyper_params.get("binning_factor")  # Extract binning factor

    num_subscan = A.scan_geometry.num_subscan
    projections_per_subscan = len(y) // num_subscan
    movie = []

    for i in range(0, num_subscan, binning_factor):  # Process in steps of binning_factor
        # Combine projections for the binned range
        y_binned = torch.stack(
            [y[j * projections_per_subscan:(j + 1) * projections_per_subscan]
             for j in range(i, min(i + binning_factor, num_subscan))],
            dim=0
        ).mean(dim=0)  # Average projections within the binning range

        # Combine projection geometries for the binned range into a single operator
        binned_geometry = ts.combine(
            *[A.scan_geometry.projection_geometries[j]
              for j in range(i, min(i + binning_factor, num_subscan))]
        )
        A_binned = ts.operator(A.volume_geometry, binned_geometry)

        # Perform reconstruction for the binned range
        assert torch.prod(torch.tensor(y_binned.shape)) == torch.prod(torch.tensor(A_binned.range_shape)), \
            "Total number of elements must match for reshaping."
        x_binned = tv_min2d(A_binned, y_binned.reshape(A_binned.range_shape), lam, num_iterations=num_iterations)

        # Append the flattened result
        movie.append(x_binned.ravel())

    # Concatenate all frames into a single 1D tensor
    movie_to_return = torch.cat(movie)
    return movie_to_return
'''   
