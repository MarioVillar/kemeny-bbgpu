"""
Small example: solve the Kemeny problem of a random profile with ME-BBRCW, BFGPU, BBGPU-Bit and BBGPU-IVM, and
compare their results and execution times.

Usage (from the repository root):
    python examples/run_example.py --n-alternatives 10 --n-voters 100 --seed 0

Each method is executed twice: the first call compiles the Numba/CUDA code, and the second one is timed.
Use --cpu-only to run only ME-BBRCW on a machine without a CUDA-capable GPU.
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from kemeny_bbgpu import (  # noqa: E402
    get_B_outranking_matrix,
    get_initial_solution,
    get_outranking_matrix,
    kemeny_bb_stackless,
    kemeny_d_rk_om_without_ties,
)


def random_profile(n_a: int, n_v: int, seed: int) -> np.ndarray:
    """Profile of n_v rankings of n_a alternatives drawn uniformly at random (hard, highly dispersed instances)."""
    rng = np.random.default_rng(seed)
    return np.array([rng.permutation(n_a) for _ in range(n_v)], dtype=np.int8)


def timed(func, *args, **kwargs):
    func(*args, **kwargs)  # Warm-up call: JIT compilation
    start = time.perf_counter()
    result = func(*args, **kwargs)
    return result, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-alternatives", type=int, default=10)
    parser.add_argument("--n-voters", type=int, default=101, help="an odd number avoids pairwise ties")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tpb", type=int, default=128, help="threads per block of the BBGPU kernels")
    parser.add_argument("--tpb-bfgpu", type=int, default=512, help="threads per block of the BFGPU kernel")
    parser.add_argument("--cpu-only", action="store_true", help="run only ME-BBRCW")
    args = parser.parse_args()

    #######################################################
    # PROFILE, OUTRANKING MATRIX AND INITIAL SOLUTION
    rankings = random_profile(n_a=args.n_alternatives, n_v=args.n_voters, seed=args.seed)
    om = get_outranking_matrix(rankings)

    b_om = get_B_outranking_matrix(om)
    has_condorcet_rk = len(np.unique(b_om.sum(axis=1))) == args.n_alternatives

    # Initial solution (best of Borda and OM-colsums) and its Kendall distance, used as initial upper bound
    init_sol, init_upper_bound = get_initial_solution(om, rankings)

    print(f"Profile: {args.n_voters} voters, {args.n_alternatives} alternatives (seed {args.seed})")
    print(f"Condorcet ranking exists: {has_condorcet_rk}")
    print(f"Initial solution {init_sol.tolist()}, Kemeny distance {2 * init_upper_bound}\n")

    #######################################################
    # RUN THE METHODS
    results = {}

    (dist, rks), t = timed(kemeny_bb_stackless, om, init_sol, init_upper_bound)
    results["ME-BBRCW (CPU)"] = (dist, rks, t)

    if not args.cpu_only:
        from kemeny_bbgpu.bbgpu import bbgpu_bitwise_host, bbgpu_ivm_host
        from kemeny_bbgpu.bfgpu import gpu_brute_host

        (dist, rks), t = timed(gpu_brute_host, om, TPB=args.tpb_bfgpu)
        results["BFGPU (GPU)"] = (dist, rks, t)

        (d_0, dist, rks), t = timed(bbgpu_bitwise_host, om, init_sol, init_upper_bound, TPB=args.tpb)
        results["BBGPU-Bit (GPU)"] = (dist, rks, t)

        (d_0, dist, rks), t = timed(bbgpu_ivm_host, om, init_sol, init_upper_bound, TPB=args.tpb)
        results["BBGPU-IVM (GPU)"] = (dist, rks, t)

        if d_0 is not None:
            print(f"BBGPU initial depth d_0 = {d_0}\n")

    #######################################################
    # COMPARE THE RESULTS
    print(f"{'Method':<18}{'Kemeny distance':>16}{'Time (s)':>12}  First Kemeny ranking (number of distinct rankings found)")
    for name, (dist, rks, t) in results.items():
        unique_rks = np.unique(np.asarray(rks, dtype=np.int64), axis=0)
        print(f"{name:<18}{dist:>16}{t:>12.4f}  {unique_rks[0].tolist()} (of {len(unique_rks)} found)")

    dists = {dist for dist, _, _ in results.values()}
    all_valid = all(
        kemeny_d_rk_om_without_ties(np.asarray(rk, dtype=np.int64), om) == dist
        for dist, rks, _ in results.values()
        for rk in rks
    )

    print()
    print(f"All methods return the same Kemeny distance: {len(dists) == 1}")
    print(f"Every returned ranking attains that distance: {all_valid}")


if __name__ == "__main__":
    main()
