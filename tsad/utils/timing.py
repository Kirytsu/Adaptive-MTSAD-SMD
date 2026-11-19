"""Wall-clock measurement that waits for the GPU, so a timer reads the work it brackets."""
import time


def sync() -> None:
    """`torch.cuda.synchronize()` when CUDA is present: kernels are asynchronous, so a timer read without it stops early."""
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(fn, *args, **kwargs):
    """`(fn(*args, **kwargs), seconds)`, with the GPU drained before the clock starts and before it is read."""
    sync()
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    sync()
    return out, time.perf_counter() - t0

