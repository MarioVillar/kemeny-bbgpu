# BBGPU: GPU branch and bound for the Kemeny problem

This repository contains Numba implementations of exact algorithms for the Kemeny rank aggregation problem:

| Method | Device | Function | Description |
|---|---|---|---|
| ME-BBRCW | CPU | `kemeny_bbgpu.me_bbrcw.kemeny_bb_stackless` | Sequential branch and bound with Condorcet winner and Azzini & Munda pruning (state of the art, Rico et al., 2023) |
| BFGPU | GPU | `kemeny_bbgpu.bfgpu.gpu_brute_host` | GPU brute force over all the rankings, assigned to threads by their factoradic index (state of the art, Rico et al., 2023) |
| BBGPU-Bit | GPU | `kemeny_bbgpu.bbgpu.bbgpu_bitwise_host` | GPU-native branch and bound, search state stored as bitmasks in shared memory |
| BBGPU-IVM | GPU | `kemeny_bbgpu.bbgpu.bbgpu_ivm_host` | GPU-native branch and bound, search state stored as an Integer-Vector-Matrix (IVM) in shared memory |

BBGPU-Bit and BBGPU-IVM are the algorithms proposed in Chapter 4 of the PhD thesis of Mario Villar (Universidad de Oviedo). ME-BBRCW and BFGPU are re-implementations of the state-of-the-art baselines used in the comparison.

In both BBGPU variants, the search tree is split at an initial depth $d_0$, chosen so that the number of prefixes $P(d_0, m)$ is at least the number of threads that can be resident on the GPU. Each thread unranks its global index into a prefix of length $d_0$ and explores the subtree below it depth-first, with its own upper bound. The host returns the minimum distance and the rankings of the threads that attain it.

## Requirements

- Python, NumPy and Numba. For the GPU methods, a CUDA-capable NVIDIA GPU and the Numba CUDA target.
- `environment.yml` creates a conda environment with the versions used in the thesis experiments (Python 3.13, NumPy 2.4, Numba 0.65 with its built-in CUDA target, CUDA toolkit 11.8):

```bash
conda env create -f environment.yml
conda activate kemeny-bbgpu
```

With newer Numba releases, the CUDA target is provided by the separate `numba-cuda` package (`pip install "numba-cuda[cu12]"`).

ME-BBRCW and the profile utilities do not need a GPU.

## Quick start

```bash
python examples/run_example.py --n-alternatives 10 --n-voters 101 --seed 0
```

The example draws a random profile, computes the initial solution, runs the four methods (each one twice, so that JIT compilation is not timed) and checks that they all return the same Kemeny distance. Use `--cpu-only` to run only ME-BBRCW.

Usage from Python:

```python
import numpy as np
from kemeny_bbgpu import get_outranking_matrix, get_initial_solution, kemeny_bb_stackless
from kemeny_bbgpu.bbgpu import bbgpu_ivm_host, bbgpu_bitwise_host
from kemeny_bbgpu.bfgpu import gpu_brute_host

rankings = np.array([[0, 1, 2, 3], [1, 2, 0, 3], [2, 0, 1, 3]])  # one ranking per row, best alternative first
om = get_outranking_matrix(rankings)                              # om[i, j] = voters preferring i over j
init_sol, init_ub = get_initial_solution(om, rankings)            # initial ranking and its Kendall distance

dist, rks = kemeny_bb_stackless(om, init_sol, init_ub)            # CPU
d_0, dist, rks = bbgpu_ivm_host(om, init_sol, init_ub, TPB=128)   # GPU
d_0, dist, rks = bbgpu_bitwise_host(om, init_sol, init_ub, TPB=128)
dist, rks = gpu_brute_host(om, TPB=512)
```

Notes:

- Rankings are complete (no ties) and are encoded as arrays in which position `i` holds the alternative ranked `i`-th.
- The algorithms track the Kendall distance internally: the initial upper bound must be the **Kendall** distance of the initial solution, and the returned distance is the Kemeny distance (twice the Kendall distance).
- If the profile has a Condorcet ranking, it is returned directly without searching (`d_0` is then `None`).
- ME-BBRCW returns all the Kemeny rankings. The GPU methods return one ranking per thread that attains the optimum, so with ties they may return a subset of the Kemeny rankings (possibly with repetitions).
- The BBGPU kernels support at most 20 alternatives (64-bit factoradic indices).
- `create_bbgpu_workspace` builds reusable device buffers and the compiled kernel, which avoids reallocations when many profiles with the same number of alternatives and voters are solved.

## Tests

`tests/test_exactness.py` compares the four methods with an exhaustive search on small random profiles.

```bash
pytest tests                                                # on a CUDA GPU
NUMBA_ENABLE_CUDASIM=1 BBGPU_MAX_THREADS=16 pytest tests    # without a GPU, with the Numba CUDA simulator
```

`BBGPU_MAX_THREADS` overrides the number of resident GPU threads used to choose $d_0$ and to size the BFGPU launch; by default it is queried from the device.

## Repository layout

```
kemeny_bbgpu/
    bbgpu.py               BBGPU-Bit and BBGPU-IVM kernels and host launcher
    bfgpu.py               BFGPU kernel and host launcher
    me_bbrcw.py            ME-BBRCW (CPU)
    gpu_kernels_common.py  CUDA device functions shared by the kernels
    gpu_config.py          GPU properties used to size the launches
    numeric_systems.py     factoradic (Lehmer code) encoding of rankings
    profiles.py            outranking matrices, distances, Borda and OM-colsums rankings, initial solution
    bitmasks.py            CPU bitmask helpers
examples/run_example.py    runnable example
tests/test_exactness.py    exactness tests
```

## References

- N. Rico, C. R. Vela, I. Díaz. Reducing the time required to find the Kemeny ranking by exploiting a necessary condition for being a winner. *European Journal of Operational Research*, 2023. https://doi.org/10.1016/j.ejor.2022.07.031
- N. Rico, P. Alonso, I. Díaz. Kemeny ranking aggregation meets the GPU. *The Journal of Supercomputing*, 2023. https://doi.org/10.1007/s11227-023-05058-w
- I. Azzini, G. Munda. A new approach for identifying the Kemeny median ranking. *European Journal of Operational Research*, 2020. https://doi.org/10.1016/j.ejor.2019.08.033

## Citation

If you use this code, please cite the PhD thesis (citation to be added).
