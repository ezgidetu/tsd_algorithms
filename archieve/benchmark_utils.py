# bench_helpers.py
import os, sys
import psutil, resource
import torch

MB = 1024 ** 2
_PROC = psutil.Process(os.getpid())

def cpu_rss_mb() -> float:
    return _PROC.memory_info().rss / MB

def cpu_peak_rss_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform.startswith("linux"): 
        return ru / 1024.0
    return max(ru / MB, cpu_rss_mb())

def gpu_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

def gpu_reset_peaks():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

def gpu_alloc_mb() -> float:
    return float(torch.cuda.memory_allocated() / MB) if torch.cuda.is_available() else 0.0

def gpu_reserved_mb() -> float:
    return float(torch.cuda.memory_reserved() / MB) if torch.cuda.is_available() else 0.0

def gpu_peak_alloc_mb() -> float:
    return float(torch.cuda.max_memory_allocated() / MB) if torch.cuda.is_available() else 0.0

def gpu_peak_reserved_mb() -> float:
    return float(torch.cuda.max_memory_reserved() / MB) if torch.cuda.is_available() else 0.0
