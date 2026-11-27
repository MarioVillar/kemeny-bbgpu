"""
BFGPU: GPU brute force for the Kemeny problem (Rico et al., 2023), implemented with Numba CUDA.

Every complete ranking is assigned to a GPU thread through its factoradic index. Each thread evaluates a strided
chunk of rankings and keeps the best one; the host reduces the per-thread results.
"""

import math

import numba as nb
import numpy as np
from numba import cuda

from .gpu_config import max_resident_threads
from .gpu_kernels_common import mask_col_sum
from .numeric_systems import from_int_to_ranking
from .profiles import get_B_outranking_matrix, kemeny_d_rk_om_without_ties

# Distance written by the threads that do not evaluate any ranking
INVALID_DIST = -1


def gpu_brute_force_wrapper(TPB: int, N_A: int):
    """
    Create the CUDA kernel of the brute force algorithm for a given number of alternatives.

    :param TPB: threads per block
    :type TPB: int
    :param N_A: number of alternatives
    :type N_A: int
    :return: a JIT-compiled CUDA kernel (gpu_brute_force) with parameters:

        - OM: outranking matrix (2D array of uint32)
        - num_threads_global: total number of threads launched (stride between the rankings of a thread)
        - num_rks_per_thread_global: number of rankings evaluated by each thread
        - rankings: output, factoradic index of the best ranking of each thread (1D array of uint64)
        - distances: output, Kemeny distance of the best ranking of each thread, -1 if none (1D array of int64)
    :rtype: function
    """

    @cuda.jit
    def gpu_brute_force(OM, num_threads_global, num_rks_per_thread_global, rankings, distances):

        #######################################################
        # CREATE CONSTANT MEMORY ARRAYS

        OM_const = cuda.const.array_like(OM)

        #######################################################
        # CREATE THREAD REGISTERS

        stride = nb.uint64(num_threads_global)
        num_rks_per_thread = nb.uint64(num_rks_per_thread_global)

        threadAbsIdx = cuda.threadIdx.x + cuda.blockIdx.x * TPB  # Global thread index

        if threadAbsIdx >= num_threads_global:
            return

        best_cost = nb.uint32(0)  # Best cost found until now (Kendall distance)
        best_rk = nb.uint64(0)  # Best ranking found until now (factorial index)
        found = False  # Whether the thread has evaluated at least one ranking

        #######################################################
        # OBTAIN RANKING OF THE THREAD FROM ITS INDEX AND COMPUTE ITS COST

        num_rks = nb.uint64(1)  # N_A!

        for i in range(2, N_A + 1):
            num_rks *= nb.uint64(i)

        for i in range(num_rks_per_thread):
            current_cost = nb.uint32(0)  # Current cost of the ranking

            rk_idx = nb.uint64(threadAbsIdx) + nb.uint64(i) * stride

            if rk_idx >= num_rks:
                break

            rk_idx_tmp = rk_idx

            # Direct Lehmer unranking using bitmask of available alternatives.
            remaining_mask = (nb.uint32(1) << N_A) - nb.uint32(1)

            for j in range(N_A):
                block = nb.uint64(1)

                for h in range(2, N_A - j):
                    block *= nb.uint64(h)

                c = rk_idx_tmp // block
                rk_idx_tmp = rk_idx_tmp % block

                # Select c-th available alternative in ascending order.
                count = nb.uint32(0)
                for bit in range(N_A):
                    if (remaining_mask >> bit) & 1:
                        if count == c:
                            # Cost of placing `bit` before the alternatives still to be placed (OM diagonal is 0)
                            current_cost += mask_col_sum(OM_const, N_A, remaining_mask, bit)
                            remaining_mask &= nb.uint32(~(nb.uint32(1) << bit))
                            break
                        count += 1

            if not found or current_cost < best_cost:
                best_cost = current_cost
                best_rk = rk_idx
                found = True

        if found:
            distances[threadAbsIdx] = nb.int64(best_cost) * 2  # Kemeny distance = 2 * Kendall distance
            rankings[threadAbsIdx] = best_rk
        else:
            distances[threadAbsIdx] = INVALID_DIST

    return gpu_brute_force


def gpu_brute_host(OM: np.ndarray, TPB: int) -> tuple[int, np.ndarray]:
    """
    Run the BFGPU brute force algorithm.

    :param OM: Outranking matrix of the profile (complete rankings, no ties).
    :type OM: np.ndarray[int, int]
    :param TPB: Threads per block.
    :type TPB: int
    :return: (Kemeny distance, Kemeny rankings found, one per row). Each thread keeps only its first best ranking,
        so when there are ties the result is a subset of the Kemeny rankings.
    :rtype: tuple[int, np.ndarray]
    """
    N_A = OM.shape[0]

    # Compute the boolean outranking matrix
    B_OM = get_B_outranking_matrix(outrk_matrix=OM)

    # Get the number of pairwise victories for each alternative
    pairwise_victories = B_OM.sum(axis=1)

    ############################################################################################
    # CHECK IF THERE IS CONDORCET RANKING
    if len(np.unique(pairwise_victories)) == N_A:
        cr = (-pairwise_victories).argsort().astype(np.int8)

        return kemeny_d_rk_om_without_ties(rk=cr, outrk_matrix=OM), cr.reshape(1, -1)

    ############################################################################################
    # IF NO CONDORCET RANKING, EXPLORE ALL THE RANKINGS

    num_rks = math.factorial(N_A)

    n_threads = max_resident_threads()
    blocks_per_grid = (n_threads + TPB - 1) // TPB

    num_rks_per_thread = math.ceil(num_rks / n_threads)

    OM_device = cuda.to_device(OM.astype(np.uint32))
    distances_device = cuda.device_array(n_threads, dtype=np.int64)
    rankings_device = cuda.device_array(n_threads, dtype=np.uint64)

    gpu_brute_force = gpu_brute_force_wrapper(TPB=TPB, N_A=N_A)

    gpu_brute_force[blocks_per_grid, TPB](OM_device, n_threads, num_rks_per_thread, rankings_device, distances_device)

    distances_host = distances_device.copy_to_host()
    rankings_host = rankings_device.copy_to_host()

    valid = distances_host != INVALID_DIST
    distances_host = distances_host[valid]
    rankings_host = rankings_host[valid]

    kemeny_dist = int(np.min(distances_host))

    best_rks_host = rankings_host[distances_host == kemeny_dist]

    kemeny_rks = np.array([from_int_to_ranking(int(rk_int), N_A) for rk_int in best_rks_host])

    return kemeny_dist, kemeny_rks
