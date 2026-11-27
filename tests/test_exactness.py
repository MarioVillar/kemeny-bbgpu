"""
Check that the four algorithms return the exact Kemeny distance on small random profiles, compared with an
exhaustive search on the CPU, and that every ranking they return attains that distance.

Run on a CUDA GPU:
    pytest tests

Run without a GPU, with the Numba CUDA simulator (slow, so the number of resident threads is reduced):
    NUMBA_ENABLE_CUDASIM=1 BBGPU_MAX_THREADS=16 pytest tests
"""

import itertools
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from kemeny_bbgpu import get_initial_solution, get_outranking_matrix, kemeny_bb_stackless, kemeny_d_rk_om_without_ties
from kemeny_bbgpu.bbgpu import bbgpu_bitwise_host, bbgpu_ivm_host
from kemeny_bbgpu.bfgpu import gpu_brute_host

SIMULATOR = os.getenv("NUMBA_ENABLE_CUDASIM") == "1"
TPB = 8 if SIMULATOR else 128
N_ALTERNATIVES = [4, 5, 6] if SIMULATOR else [4, 5, 6, 7, 8, 9]
SEEDS = range(4) if SIMULATOR else range(20)


def exhaustive_kemeny(om: np.ndarray) -> tuple[int, set]:
    n_a = om.shape[0]
    dists = {perm: kemeny_d_rk_om_without_ties(np.array(perm), om) for perm in itertools.permutations(range(n_a))}
    best = min(dists.values())
    return best, {perm for perm, d in dists.items() if d == best}


def random_profile(n_a: int, n_v: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.array([rng.permutation(n_a) for _ in range(n_v)], dtype=np.int8)


@pytest.mark.parametrize("n_a", N_ALTERNATIVES)
@pytest.mark.parametrize("seed", SEEDS)
def test_all_methods_are_exact(n_a, seed):
    # Odd number of voters avoids pairwise ties between alternatives
    rankings = random_profile(n_a=n_a, n_v=15, seed=seed)
    om = get_outranking_matrix(rankings)
    init_sol, init_ub = get_initial_solution(om, rankings)

    opt_dist, opt_rks = exhaustive_kemeny(om)

    results = {
        "ME-BBRCW": kemeny_bb_stackless(om, init_sol, init_ub),
        "BFGPU": gpu_brute_host(om, TPB=TPB),
        "BBGPU-Bit": bbgpu_bitwise_host(om, init_sol, init_ub, TPB=TPB)[1:],
        "BBGPU-IVM": bbgpu_ivm_host(om, init_sol, init_ub, TPB=TPB)[1:],
    }

    for name, (dist, rks) in results.items():
        assert dist == opt_dist, f"{name}: distance {dist} != optimum {opt_dist}"
        for rk in rks:
            assert tuple(int(a) for a in rk) in opt_rks, f"{name}: ranking {rk} is not a Kemeny ranking"

    # ME-BBRCW returns all the Kemeny rankings
    assert {tuple(int(a) for a in rk) for rk in results["ME-BBRCW"][1]} == opt_rks
