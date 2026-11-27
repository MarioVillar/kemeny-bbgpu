"""
GPU properties used to size the kernel launches.

The number of threads that can be resident at the same time on the GPU (threads per SM x number of SMs) determines
the initial depth d_0 of the BBGPU algorithms and the number of threads of BFGPU. The values are queried from the
current CUDA device; if that is not possible, the values of the NVIDIA GeForce RTX 4070 Ti SUPER used in the thesis
experiments are used (1536 threads per SM, 66 SMs).

The environment variable ``BBGPU_MAX_THREADS`` overrides the number of resident threads (useful for testing with
the Numba CUDA simulator).
"""

import os

from numba import cuda

DEFAULT_MAX_THREADS_PER_SM = 1536
DEFAULT_MULTI_PROCESSOR_COUNT = 66


def _query_device() -> tuple[int, int]:
    try:
        dev = cuda.get_current_device()
        return int(dev.MAX_THREADS_PER_MULTI_PROCESSOR), int(dev.MULTIPROCESSOR_COUNT)
    except Exception:
        # Fallback if the CUDA context/device properties cannot be queried (e.g. CUDA simulator).
        return DEFAULT_MAX_THREADS_PER_SM, DEFAULT_MULTI_PROCESSOR_COUNT


MAX_THREADS_PER_SM, MULTI_PROCESSOR_COUNT = _query_device()


def max_resident_threads() -> int:
    """
    Return the maximum number of threads that can be resident at the same time on the GPU.

    :return: MAX_THREADS_PER_SM * MULTI_PROCESSOR_COUNT, or the value of ``BBGPU_MAX_THREADS`` if it is set.
    :rtype: int
    """
    env_value = os.getenv("BBGPU_MAX_THREADS")

    if env_value is not None:
        return int(env_value)

    return MAX_THREADS_PER_SM * MULTI_PROCESSOR_COUNT
