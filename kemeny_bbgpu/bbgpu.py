"""
BBGPU: GPU-native branch and bound for the Kemeny problem, implemented with Numba CUDA.

The search tree is split at an initial depth d_0. Each GPU thread obtains one prefix of length d_0 by unranking its
global index as a partial permutation, and then explores the subtree below that prefix depth-first, keeping its own
upper bound and best ranking. Prefixes and nodes are pruned with the upper bound, the Condorcet winner (CW) condition
and the Azzini & Munda condition. The host returns the minimum distance among the threads and the rankings of the
threads that attain it, encoded as factoradic indices.

Two representations of the per-thread search state are provided, both stored in shared memory:

- BBGPU-IVM (``bbgpu_ivm_host``): Integer-Vector-Matrix representation (matrix M of remaining alternatives per depth,
  vector V of selected positions and bitmask P of pruned positions).
- BBGPU-Bit (``bbgpu_bitwise_host``): bitmask representation (vector eta of the prefix, bitmask Q of the alternatives
  still to be explored per depth and vector Delta of the cost increments).

Both representations are limited to 20 alternatives by the 64-bit factoradic indices.
"""

import math
from dataclasses import dataclass
from functools import lru_cache

import numba as nb
import numpy as np
from numba import cuda

from .gpu_config import max_resident_threads
from .gpu_kernels_common import check_cw_and_azzini, mask_col_sum
from .numeric_systems import from_int_to_ranking, partial_permutations_count, ranking_to_factoradic_and_int
from .profiles import get_B_outranking_matrix, kemeny_d_rk_om_without_ties

# Distance written by the threads whose prefix is pruned during the initialisation (or that have no prefix)
INVALID_DIST = np.iinfo(np.uint32).max


def bbgpu_init_depth(N_A: int, max_threads: int = None) -> int:
    """
    Compute the initial depth d_0 of the BBGPU search, i.e. the length of the prefixes assigned to the GPU threads.

    The initial depth is the minimum value such that the number of partial permutations of that size from N_A
    alternatives is at least the maximum number of threads that can be resident on the GPU.

    :param N_A: number of alternatives of the rankings in the problem
    :type N_A: int
    :param max_threads: maximum number of resident threads, defaults to the value of the current GPU
    :type max_threads: int, optional
    :return: initial depth for the branch-and-bound search on GPU
    :rtype: int
    """
    MAX_THREADS_GPU = max_resident_threads() if max_threads is None else max_threads
    d_0 = 0

    num_valid_nodes = partial_permutations_count(n_a=N_A, k=d_0)

    while num_valid_nodes < MAX_THREADS_GPU and d_0 < N_A - 2:  # d_0 < N_A - 2 is the leaf node condition
        d_0 += 1
        num_valid_nodes = partial_permutations_count(n_a=N_A, k=d_0)

    return d_0


@cuda.jit(device=True)
def initialise_prefix(
    N_A: int,
    D_0: int,
    threadAbsIdx: int,
    factorials_const,
    OM_const,
    B_OM_const,
    azzini_thresholds_const,
    upper_bound,
) -> tuple[bool, int, int, int]:
    """
    Recover the prefix of the ranking corresponding to the thread index and compute its cost. Also check if the
    prefix would be pruned according to the upper bound, Condorcet and Azzini criteria.

    :param N_A: number of alternatives of the rankings in the problem (not of the prefix)
    :type N_A: int
    :param D_0: initial depth for the branch-and-bound search, i.e., size of the prefix to be recovered
    :type D_0: int
    :param threadAbsIdx: absolute index of the thread in the grid, i.e. the index of the partial permutation
    :type threadAbsIdx: int
    :param factorials_const: precomputed factorials, where factorials_const[i] = (N_A - i - 1)!
    :param OM_const: outranking matrix
    :param B_OM_const: boolean outranking matrix
    :param azzini_thresholds_const: precomputed thresholds for the Azzini pruning criterion
    :param upper_bound: current upper bound for the branch-and-bound search

    :return: tuple with the following values:
    - prefix_pruned: whether the prefix of the thread is pruned
    - remaining: bitmask of the alternatives that are not in the prefix
    - current_cost: Kendall distance of the recovered prefix to the profile
    - factorial_prefix: factorial weight of the prefix in the factoradic index of any ranking that starts with it
    :rtype: tuple[bool, int, int, int]
    """
    #######################################################
    # OBTAIN PREFIX OF THE THREAD FROM ITS INDEX

    factorial_prefix = nb.uint64(0)
    current_cost = nb.uint32(0)  # Current cost of the node
    remaining = nb.uint32((1 << N_A) - 1)  # Bitmask with all alternatives available (bits 0..N_A-1 set to 1)
    rk_subidx = nb.uint64(threadAbsIdx)

    # Bitmask with bits 0..N_A-1 set to 1 (available elements)
    avail_mask = (nb.uint32(1) << N_A) - nb.uint32(1)

    for i in range(D_0):
        # Number of partial permutations of size D_0 - i - 1 from N_A - i - 1 elements
        block_size = 1

        for j in range(N_A - i - 1, N_A - D_0, -1):
            block_size *= j

        # Index of the element to be chosen among the available ones
        c = nb.int32(rk_subidx // block_size)
        # Index of the partial permutation within the block of permutations with the same prefix
        rk_subidx = rk_subidx % block_size

        factorial_prefix += nb.uint64(c) * factorials_const[i]

        # Find the c-th set bit in avail_mask
        scan_mask = avail_mask

        prefix_alt = nb.uint8(0)

        for j in range(N_A):
            if scan_mask & 1:
                if c == 0:
                    prefix_alt = nb.uint8(j)

                    # Remove this element from avail_mask
                    avail_mask ^= nb.uint32(1) << j

                    #######################################################
                    # COMPUTE THE COST OF THE PREFIX
                    # Delta of appending prefix_alt: sum of OM[remaining, prefix_alt].
                    current_cost += mask_col_sum(OM_const, N_A, avail_mask, prefix_alt)

                    if current_cost > upper_bound:
                        return True, remaining, current_cost, factorial_prefix

                    break
                c -= nb.int32(1)
            scan_mask >>= 1

        #######################################################
        # CHECK IF THE PREFIX HAS ALREADY BEEN PRUNED
        azzini_cond = nb.uint32(0)

        # Single pass over active alternatives: compute both CW and Azzini criteria
        for alt in range(0, prefix_alt):
            if ((remaining >> nb.uint32(alt)) & 1) == 0:
                continue

            # Check if this alternative is Condorcet winner
            pairwise_wins = nb.uint32(0)

            for j in range(0, alt):
                # Only account for alternatives still active in remaining
                in_remaining = (remaining >> nb.uint32(j)) & nb.uint32(1)
                pairwise_wins += B_OM_const[alt, j] * in_remaining

            for j in range(alt + 1, N_A):
                # Only account for alternatives still active in remaining
                in_remaining = (remaining >> nb.uint32(j)) & nb.uint32(1)
                pairwise_wins += B_OM_const[alt, j] * in_remaining

            # Prune prefix if another Condorcet winner is found
            if pairwise_wins == N_A - 1 - i:
                return True, remaining, current_cost, factorial_prefix

            azzini_cond += OM_const[prefix_alt, alt]

        # Single pass over active alternatives: compute both CW and Azzini criteria
        for alt in range(prefix_alt + 1, N_A):
            if ((remaining >> nb.uint32(alt)) & 1) == 0:
                continue

            # Check if this alternative is Condorcet winner
            pairwise_wins = nb.uint32(0)

            for j in range(0, alt):
                # Only account for alternatives still active in remaining
                in_remaining = (remaining >> nb.uint32(j)) & nb.uint32(1)
                pairwise_wins += B_OM_const[alt, j] * in_remaining

            for j in range(alt + 1, N_A):
                # Only account for alternatives still active in remaining
                in_remaining = (remaining >> nb.uint32(j)) & nb.uint32(1)
                pairwise_wins += B_OM_const[alt, j] * in_remaining

            # Prune prefix if another Condorcet winner is found
            if pairwise_wins == N_A - 1 - i:
                return True, remaining, current_cost, factorial_prefix

            azzini_cond += OM_const[prefix_alt, alt]

        # Prune prefix if it does not meet Azzini condition
        if azzini_cond < azzini_thresholds_const[i]:
            return True, remaining, current_cost, factorial_prefix

        remaining &= nb.uint32(~(nb.uint32(1) << prefix_alt))

    return False, remaining, current_cost, factorial_prefix


########################################################################################################################
# BBGPU-Bit
########################################################################################################################


def bbgpu_bitwise_wrapper(TPB: int, N_A: int, D_0: int):
    """
    Create the CUDA kernel of BBGPU-Bit, the branch and bound that represents the search state with bitmasks.

    Shared memory per block: prefixes TPB * (N_A - D_0 - 1) (uint8), nextmasks TPB * N_A (uint32) and deltas
    TPB * N_A (uint32).

    :param TPB: threads per block
    :type TPB: int
    :param N_A: number of alternatives
    :type N_A: int
    :param D_0: initial depth for the branch-and-bound search
    :type D_0: int
    :return: a JIT-compiled CUDA kernel (bbgpu_bitwise) with parameters:

        - OM: outranking matrix (2D array of uint32)
        - B_OM: boolean outranking matrix (2D array of bool)
        - azzini_thresholds: pruning thresholds for Azzini condition (1D array of uint32)
        - factorials: factorials (N_A - 1)!, ..., 0! (1D array of uint64)
        - init_upper_bound: initial upper bound (Kendall distance of the initial solution)
        - best_rk: factoradic index of the initial solution
        - best_rks: output, factoradic index of the best ranking of each thread (1D array of uint64)
        - best_dists: output, Kemeny distance of the best ranking of each thread (1D array of uint32)
    :rtype: function
    """
    # Another alternative to dynamically allocate shared memory: https://curiouscoding.nl/posts/numba-cuda-speedup/#v15-dynamic-shared-memory
    shared_prefix_size = TPB * (N_A - D_0 - 1)
    shared_nextmasks_size = TPB * N_A
    shared_deltas_size = TPB * N_A

    @cuda.jit
    def bbgpu_bitwise(
        OM,
        B_OM,
        azzini_thresholds,
        factorials,
        init_upper_bound: int,
        best_rk: int,
        best_rks,
        best_dists,
    ):

        #######################################################
        # CREATE CONSTANT MEMORY ARRAYS

        OM_const = cuda.const.array_like(OM)
        B_OM_const = cuda.const.array_like(B_OM)
        azzini_thresholds_const = cuda.const.array_like(azzini_thresholds)
        factorials_const = cuda.const.array_like(factorials)

        #######################################################
        # CREATE THREAD REGISTERS

        threadIdx = cuda.threadIdx.x  # Thread index in the block
        block_idx = cuda.blockIdx.x  # Block index in the grid

        threadAbsIdx = threadIdx + block_idx * TPB  # Global thread index

        depth = nb.int32(0)  # Current depth
        best_rk = nb.uint64(best_rk)  # Best ranking found until now (factorial index)
        upper_bound = nb.uint32(init_upper_bound)
        current_cost = nb.uint32(0)  # Current cost of the node
        factorial_prefix = nb.uint64(0)

        remaining = nb.uint32((1 << N_A) - 1)  # Bitmask with all alternatives available (bits 0..N_A-1 set to 1)

        #######################################################
        # CREATE SHARED MEMORY ARRAYS
        prefixes = cuda.shared.array(shared_prefix_size, dtype=nb.uint8)
        nextmasks_per_depth = cuda.shared.array(shared_nextmasks_size, dtype=nb.uint32)
        deltas_per_depth = cuda.shared.array(shared_deltas_size, dtype=nb.uint32)

        #######################################################
        # OBTAIN PREFIX OF THE THREAD FROM ITS INDEX

        num_partial_perms = 1  # Total number of partial permutations of size D_0 from N_A elements

        for i in range(D_0):
            num_partial_perms *= N_A - i

        if threadAbsIdx < 0 or threadAbsIdx >= num_partial_perms:
            best_dists[threadAbsIdx] = nb.uint32(INVALID_DIST)
            return

        prefix_pruned, remaining, current_cost, factorial_prefix = initialise_prefix(
            N_A,
            D_0,
            threadAbsIdx,
            factorials_const,
            OM_const,
            B_OM_const,
            azzini_thresholds_const,
            upper_bound,
        )

        if prefix_pruned:
            best_dists[threadAbsIdx] = nb.uint32(INVALID_DIST)
            return

        #######################################################
        # INITIALIZATION OF SHARED MEMORY VARIABLES

        for i in range(1, N_A - D_0):
            nextmasks_per_depth[i * TPB + threadIdx] = nb.uint32(0)

        for i in range(0, N_A - D_0):
            deltas_per_depth[i * TPB + threadIdx] = nb.uint32(0)

        # #######################################################
        # MAIN LOOP: EXPAND NODES UNTIL B&B finishes

        nextmasks_per_depth[threadIdx], cw = check_cw_and_azzini(
            OM_const, B_OM_const, azzini_thresholds_const[D_0], remaining
        )

        while depth > 0 or (depth == 0 and nextmasks_per_depth[threadIdx] > 0):
            if cuda.popc(remaining) > 1 and nextmasks_per_depth[depth * TPB + threadIdx] > 0:
                #######################################################
                # GET NEXT ALTERNATIVE WITH UPPER BOUND

                # Index of next alternative to be appended: first bit set to 1 in the mask of the current depth.
                #       ffs returns 1-based index, so subtract 1 to get 0-based index
                next_alt = cuda.ffs(nextmasks_per_depth[depth * TPB + threadIdx]) - 1

                clear_mask = nb.uint32(~(nb.uint32(1) << next_alt))  # Mask with 0 in next_alt position and 1s elsewhere
                nextmasks_per_depth[depth * TPB + threadIdx] &= clear_mask

                # Set next_alt to 0 in remaining
                remaining &= clear_mask

                # Cost increase (delta) of appending next_alt: sum of column next_alt over the remaining alternatives
                delta = mask_col_sum(OM_const, N_A, remaining, next_alt)

                #######################################################
                # Check pruning condition with upper bound
                if current_cost + delta > upper_bound:
                    # Restore the alternative in remaining mask and prune node
                    remaining |= nb.uint32(1) << next_alt

                else:
                    #######################################################
                    # EXPAND CHILD NODES

                    # Update current cost and store delta
                    current_cost += delta
                    deltas_per_depth[depth * TPB + threadIdx] = delta

                    # Update prefix
                    prefixes[depth * TPB + threadIdx] = next_alt

                    # Increase depth
                    depth += 1

                    ############################
                    # CHECK IF IT IS LEAF NODE
                    if depth == N_A - 1 - D_0:
                        # Update solution if better than current best
                        if current_cost < upper_bound:
                            upper_bound = current_cost  # Update upper bound

                            # Compute factorial index of the complete ranking and store it as best solution
                            best_rk = factorial_prefix

                            last_alt = cuda.ffs(remaining) - 1

                            # Prefix digits [0..D_0-1] are already weighted in factorial_prefix.
                            # Reconstruct only suffix Lehmer digits [D_0..N_A-2] from prefixes.
                            for i in range(N_A - D_0 - 1):
                                lehmer_digit = nb.uint32(0)

                                prefix_i_idx = i * TPB + threadIdx

                                for j in range(i + 1, N_A - D_0 - 1):
                                    if prefixes[j * TPB + threadIdx] < prefixes[prefix_i_idx]:
                                        lehmer_digit += nb.uint32(1)

                                if last_alt < prefixes[prefix_i_idx]:
                                    lehmer_digit += nb.uint32(1)

                                # factorials_const[i] corresponds to factorial(N_A - 1 - i)
                                best_rk += lehmer_digit * factorials_const[D_0 + i]

                    else:

                        ############################
                        # CHECK CW AND AZZINI CONDITION

                        nextmasks_per_depth[depth * TPB + threadIdx], cw = check_cw_and_azzini(
                            OM_const, B_OM_const, azzini_thresholds_const[D_0 + depth], remaining
                        )

            else:
                #######################################################
                # BACKTRACK TO PREVIOUS NODE

                # Decrease depth
                depth -= 1

                if depth >= 0:
                    # Remove delta of cost
                    current_cost -= deltas_per_depth[depth * TPB + threadIdx]

                    # Restore alternative in remaining (but not in next_masks_depth)
                    remaining |= nb.uint32(1) << prefixes[depth * TPB + threadIdx]

        best_rks[threadAbsIdx] = best_rk
        best_dists[threadAbsIdx] = upper_bound * 2  # Multiply by 2 to get the Kemeny distance from the Kendall distance

    return bbgpu_bitwise


@lru_cache(maxsize=64)
def _get_bbgpu_bitwise_kernel(TPB: int, N_A: int, D_0: int):
    """Cache compiled CUDA dispatcher for fixed launch/static-shape parameters."""
    return bbgpu_bitwise_wrapper(TPB=TPB, N_A=N_A, D_0=D_0)


########################################################################################################################
# BBGPU-IVM
########################################################################################################################


def bbgpu_ivm_wrapper(TPB: int, N_A: int, D_0: int):
    """
    Create the CUDA kernel of BBGPU-IVM, the branch and bound that represents the search state with an
    Integer-Vector-Matrix (IVM) structure.

    Shared memory per block: IVM matrix TPB * (N_A - D_0 - 1) * (N_A - D_0 + 2) / 2 (uint8), IVM vector
    TPB * (N_A - D_0 - 1) (uint8) and pruned bitmasks TPB * (N_A - D_0 - 1) (uint32).

    :param TPB: threads per block
    :type TPB: int
    :param N_A: number of alternatives
    :type N_A: int
    :param D_0: initial depth for the branch-and-bound search
    :type D_0: int
    :return: a JIT-compiled CUDA kernel (bbgpu_ivm) with the same parameters as the BBGPU-Bit kernel.
    :rtype: function
    """
    # Another alternative to dynamically allocate shared memory: https://curiouscoding.nl/posts/numba-cuda-speedup/#v15-dynamic-shared-memory
    shared_ivm_size = TPB * (N_A - D_0 - 1) * (N_A - D_0 + 2) // 2
    shared_v_vector_size = TPB * (N_A - D_0 - 1)
    shared_pruned_size = TPB * (N_A - D_0 - 1)

    @cuda.jit
    def bbgpu_ivm(
        OM,
        B_OM,
        azzini_thresholds,
        factorials,
        init_upper_bound: int,
        best_rk: int,
        best_rks,
        best_dists,
    ):

        #######################################################
        # CREATE CONSTANT MEMORY ARRAYS

        OM_const = cuda.const.array_like(OM)
        B_OM_const = cuda.const.array_like(B_OM)
        azzini_thresholds_const = cuda.const.array_like(azzini_thresholds)
        factorials_const = cuda.const.array_like(factorials)

        #######################################################
        # CREATE THREAD REGISTERS

        threadIdx = cuda.threadIdx.x  # Thread index in the block

        threadAbsIdx = threadIdx + cuda.blockIdx.x * TPB  # Global thread index

        depth = nb.int32(0)  # Current depth
        best_rk = nb.uint64(best_rk)  # Best ranking found until now (factorial index)
        factorial_prefix = nb.uint64(0)
        upper_bound = nb.uint32(init_upper_bound)
        current_cost = nb.uint32(0)  # Current cost of the node

        #######################################################
        # CREATE SHARED MEMORY ARRAYS
        # IVM matrix indexing: TPB * depth * (2 * N_A - 2 * D_0 - depth + 1) // 2 + TPB * col + threadIdx
        ivm_matrixes = cuda.shared.array(shared_ivm_size, dtype=nb.uint8)

        ivm_vectors = cuda.shared.array(shared_v_vector_size, dtype=nb.uint8)
        # IVM vector indexing: TPB * depth + threadIdx

        pruned_per_depth = cuda.shared.array(shared_pruned_size, dtype=nb.uint32)
        # Pruned mask indexing: TPB * depth + threadIdx

        for i in range(N_A - D_0 - 1):
            ivm_vectors[i * TPB + threadIdx] = nb.uint8(0)

        for i in range(N_A - D_0 - 1):
            pruned_per_depth[i * TPB + threadIdx] = nb.uint32(0)

        #######################################################
        # OBTAIN PREFIX AND INITIALIZE IVM OF THE THREAD FROM ITS INDEX
        #   AND CHECK IF THE PREFIX HAS ALREADY BEEN PRUNED

        num_prefixes = 1  # Total number of partial permutations of size D_0 from N_A elements

        for i in range(D_0):
            num_prefixes *= N_A - i

        if threadAbsIdx >= num_prefixes:
            best_dists[threadAbsIdx] = nb.uint32(INVALID_DIST)
            return

        prefix_pruned, remaining, current_cost, factorial_prefix = initialise_prefix(
            N_A,
            D_0,
            threadAbsIdx,
            factorials_const,
            OM_const,
            B_OM_const,
            azzini_thresholds_const,
            upper_bound,
        )

        if prefix_pruned:
            best_dists[threadAbsIdx] = nb.uint32(INVALID_DIST)
            return

        # Fill IVM row 0 with the remaining alternatives (in ascending order) from the bitmask
        # returned by initialise_prefix. This is the first row used by the main B&B loop.
        w = nb.uint32(0)

        for bit in range(N_A):
            if (remaining >> bit) & nb.uint32(1):
                ivm_matrixes[w * TPB + threadIdx] = nb.int8(bit)
                w += nb.uint32(1)

        # #######################################################
        # MAIN LOOP: EXPAND NODES UNTIL B&B finishes

        ############################
        # CHECK CW AND AZZINI CONDITION

        for alt_col in range(N_A - D_0):
            pairwise_wins = nb.uint32(0)
            azzini_cond = nb.uint32(0)

            alt_d_i = ivm_matrixes[TPB * alt_col + threadIdx]

            # Check if this alternative is the Condorcet winner
            for j in range(N_A - D_0):
                pairwise_wins += B_OM_const[alt_d_i, ivm_matrixes[TPB * j + threadIdx]]
                azzini_cond += OM_const[alt_d_i, ivm_matrixes[TPB * j + threadIdx]]

            # Prune other alternatives if this one is the Condorcet winner
            if pairwise_wins == N_A - 1 - D_0:
                # Set to 1 all bits except the one of alt_col in pruned mask
                pruned_per_depth[threadIdx] = nb.uint32(~(nb.uint32(1) << alt_col))

            # Prune this alternative if it does not meet Azzini condition
            elif azzini_cond < azzini_thresholds_const[D_0]:
                # Set bit alt_col to 1 in pruned mask
                pruned_per_depth[threadIdx] |= nb.uint32(1) << alt_col

        # Continue until all the alternatives in the D_0 level have been explored
        while depth >= 0 and ivm_vectors[threadIdx] < (N_A - D_0):

            # Check if there are alternatives to explore in the current depth
            if depth < (N_A - D_0 - 1) and ivm_vectors[depth * TPB + threadIdx] < (N_A - D_0 - depth):
                depth_idx = depth * TPB + threadIdx
                vector_pos = ivm_vectors[depth_idx]

                # Alternative is already pruned (CW or Azzini)
                if (pruned_per_depth[depth_idx] >> vector_pos) & nb.uint32(1):
                    ivm_vectors[depth_idx] += 1

                else:
                    row_base = TPB * depth * (2 * N_A - 2 * D_0 - depth + 1) // 2

                    # Get next alternative to explore in the current depth
                    alt = ivm_matrixes[row_base + TPB * vector_pos + threadIdx]

                    # Cost increase (delta) of appending alt: sum of column alt over the remaining alternatives
                    delta = nb.uint32(0)

                    for j in range(N_A - D_0 - depth):
                        delta += OM_const[ivm_matrixes[row_base + TPB * j + threadIdx], alt]

                    #######################################################
                    # Check pruning condition with upper bound
                    if current_cost + delta > upper_bound:
                        # Prune node: move to the next position of the current depth
                        ivm_vectors[depth_idx] += 1

                    else:
                        #######################################################
                        # EXPAND CHILD NODES

                        # Update current cost
                        current_cost += delta

                        # Increase depth
                        depth += 1

                        ############################
                        # CHECK IF IT IS LEAF NODE
                        if depth == N_A - 1 - D_0:
                            # Update solution if better than current best
                            if current_cost < upper_bound:

                                upper_bound = current_cost  # Update upper bound

                                # Lehmer/factoradic index from IVM selections. At depth i, ivm_vectors[i] stores the
                                # selected position in row i, which is exactly the Lehmer digit for that depth.
                                best_rk = factorial_prefix

                                # The last alternative is the single remaining element; its Lehmer digit is always 0.
                                for i in range(N_A - D_0 - 1):
                                    best_rk += nb.uint64(ivm_vectors[i * TPB + threadIdx]) * factorials_const[D_0 + i]

                        else:

                            # Update IVM matrix for next depth: copy current depth and remove the alternative of the current position
                            next_row_base = TPB * depth * (2 * N_A - 2 * D_0 - depth + 1) // 2
                            prev_depth = depth - 1
                            prev_row_base = TPB * prev_depth * (2 * N_A - 2 * D_0 - prev_depth + 1) // 2

                            w = 0
                            for h in range(N_A - D_0 - prev_depth):
                                if h != vector_pos:
                                    ivm_matrixes[next_row_base + w * TPB + threadIdx] = ivm_matrixes[
                                        prev_row_base + h * TPB + threadIdx
                                    ]

                                    w += 1

                            # Update IVM vector to explore next depth
                            ivm_vectors[depth * TPB + threadIdx] = 0

                            ############################
                            # CHECK CW AND AZZINI CONDITION

                            pruned_per_depth[depth * TPB + threadIdx] = nb.uint32(0)

                            curr_row_base = TPB * depth * (2 * N_A - 2 * D_0 - depth + 1) // 2
                            curr_row_len = N_A - D_0 - depth

                            for alt_col in range(curr_row_len):
                                pairwise_wins = nb.uint32(0)
                                azzini_cond = nb.uint32(0)

                                alt_d_i = ivm_matrixes[curr_row_base + TPB * alt_col + threadIdx]

                                # Check if this alternative is the Condorcet winner
                                for j in range(curr_row_len):
                                    alt_j = ivm_matrixes[curr_row_base + TPB * j + threadIdx]
                                    pairwise_wins += B_OM_const[alt_d_i, alt_j]
                                    azzini_cond += OM_const[alt_d_i, alt_j]

                                # Prune other alternatives if this one is the Condorcet winner
                                if pairwise_wins == N_A - 1 - depth - D_0:
                                    # Set to 1 all bits except the one of alt_col in pruned mask
                                    pruned_per_depth[depth * TPB + threadIdx] = nb.uint32(~(nb.uint32(1) << alt_col))

                                # Prune this alternative if it does not meet Azzini condition
                                elif azzini_cond < azzini_thresholds_const[D_0 + depth]:
                                    # Set bit alt_col to 1 in pruned mask
                                    pruned_per_depth[depth * TPB + threadIdx] |= nb.uint32(1) << alt_col

            else:
                #######################################################
                # BACKTRACK TO PREVIOUS NODE

                # Decrease depth
                depth -= 1

                if depth >= 0:
                    depth_idx = depth * TPB + threadIdx
                    row_base = TPB * depth * (2 * N_A - 2 * D_0 - depth + 1) // 2

                    # Get the alternative that was explored in last step
                    alt = ivm_matrixes[row_base + TPB * ivm_vectors[depth_idx] + threadIdx]

                    ivm_vectors[depth_idx] += 1

                    # Remove the cost increase of having appended alt
                    for j in range(N_A - D_0 - depth):
                        current_cost -= OM_const[ivm_matrixes[row_base + TPB * j + threadIdx], alt]

        best_rks[threadAbsIdx] = best_rk
        best_dists[threadAbsIdx] = upper_bound * 2  # Multiply by 2 to get the Kemeny distance from the Kendall distance

    return bbgpu_ivm


@lru_cache(maxsize=64)
def _get_bbgpu_ivm_kernel(TPB: int, N_A: int, D_0: int):
    """Cache compiled CUDA dispatcher for fixed launch/static-shape parameters."""
    return bbgpu_ivm_wrapper(TPB=TPB, N_A=N_A, D_0=D_0)


########################################################################################################################
# HOST LAUNCHER (shared by both kernels)
########################################################################################################################


@dataclass
class BbgpuWorkspace:
    """Reusable device buffers and compiled kernel for repeated calls with the same N_A, N_V and TPB."""

    variant: str
    TPB: int
    N_A: int
    N_V: int
    D_0: int
    n_threads: int
    blocks_per_grid: int
    kernel: object
    OM_device: object
    B_OM_device: object
    azzini_thresholds_device: object
    factorials_device: object
    best_rks_device: object
    best_dists_device: object


def create_bbgpu_workspace(variant: str, N_A: int, N_V: int, TPB: int) -> BbgpuWorkspace:
    """
    Create reusable device buffers and constants for repeated BBGPU calls.

    :param variant: "ivm" (BBGPU-IVM) or "bitwise" (BBGPU-Bit)
    :type variant: str
    :param N_A: number of alternatives
    :type N_A: int
    :param N_V: number of voters
    :type N_V: int
    :param TPB: threads per block
    :type TPB: int
    :return: workspace
    :rtype: BbgpuWorkspace
    """
    if variant not in ("ivm", "bitwise"):
        raise ValueError(f"Invalid variant '{variant}'. Must be 'ivm' or 'bitwise'.")

    if N_A > 20:
        raise ValueError("BBGPU supports at most 20 alternatives (64-bit factoradic indices).")

    d_0 = bbgpu_init_depth(N_A=N_A)

    n_threads = partial_permutations_count(n_a=N_A, k=d_0)
    blocks_per_grid = (n_threads + TPB - 1) // TPB

    azzini_thresholds = np.array([N_V * (i - 1) / 2 for i in range(N_A, 0, -1)], dtype=np.uint32)
    factorials = np.array([math.factorial(i) for i in range(N_A - 1, -1, -1)], dtype=np.uint64)

    kernel_getter = _get_bbgpu_ivm_kernel if variant == "ivm" else _get_bbgpu_bitwise_kernel

    return BbgpuWorkspace(
        variant=variant,
        TPB=TPB,
        N_A=N_A,
        N_V=N_V,
        D_0=d_0,
        n_threads=n_threads,
        blocks_per_grid=blocks_per_grid,
        kernel=kernel_getter(TPB=TPB, N_A=N_A, D_0=d_0),
        OM_device=cuda.device_array((N_A, N_A), dtype=np.uint32),
        B_OM_device=cuda.device_array((N_A, N_A), dtype=np.bool_),
        azzini_thresholds_device=cuda.to_device(azzini_thresholds),
        factorials_device=cuda.to_device(factorials),
        # One entry per launched thread (the last block may contain threads without prefix)
        best_rks_device=cuda.device_array(blocks_per_grid * TPB, dtype=np.uint64),
        best_dists_device=cuda.device_array(blocks_per_grid * TPB, dtype=np.uint32),
    )


def _is_valid_workspace(workspace: BbgpuWorkspace, variant: str, N_A: int, N_V: int, TPB: int) -> bool:
    return (
        workspace is not None
        and workspace.variant == variant
        and workspace.N_A == N_A
        and workspace.N_V == N_V
        and workspace.TPB == TPB
    )


def _bbgpu_host(
    variant: str,
    OM: np.ndarray,
    init_sol: np.ndarray,
    init_upper_bound: int,
    TPB: int,
    workspace: BbgpuWorkspace = None,
) -> tuple[int, int, np.ndarray]:
    N_A = OM.shape[0]
    N_V = OM[0][1] + OM[1][0]

    # Compute the boolean outranking matrix
    B_OM = get_B_outranking_matrix(outrk_matrix=OM)

    # Get the number of pairwise victories for each alternative
    pairwise_victories = B_OM.sum(axis=1)

    ############################################################################################
    # CHECK IF THERE IS CONDORCET RANKING
    if len(np.unique(pairwise_victories)) == N_A:
        cr = (-pairwise_victories).argsort().astype(np.int8)

        return None, kemeny_d_rk_om_without_ties(rk=cr, outrk_matrix=OM), cr.reshape(1, -1)

    ############################################################################################
    # IF NO CONDORCET RANKING, EXECUTE THE BRANCH AND BOUND ALGORITHM

    _, init_sol_int = ranking_to_factoradic_and_int(rk=init_sol)

    if not _is_valid_workspace(workspace=workspace, variant=variant, N_A=N_A, N_V=N_V, TPB=TPB):
        workspace = create_bbgpu_workspace(variant=variant, N_A=N_A, N_V=N_V, TPB=TPB)

    workspace.OM_device.copy_to_device(OM.astype(np.uint32))
    workspace.B_OM_device.copy_to_device(B_OM.astype(np.bool_))

    workspace.kernel[workspace.blocks_per_grid, TPB](
        workspace.OM_device,
        workspace.B_OM_device,
        workspace.azzini_thresholds_device,
        workspace.factorials_device,
        init_upper_bound,
        init_sol_int,
        workspace.best_rks_device,
        workspace.best_dists_device,
    )

    best_rks_host = workspace.best_rks_device.copy_to_host()
    best_dists_host = workspace.best_dists_device.copy_to_host()

    valid_idx = np.flatnonzero(best_dists_host != INVALID_DIST)

    if valid_idx.size == 0:
        raise ValueError("No valid distance found in GPU results.")

    best_dists_host = best_dists_host[valid_idx]
    best_rks_host = best_rks_host[valid_idx]

    kemeny_dist = int(np.min(best_dists_host))

    kemeny_rks = np.array(
        [from_int_to_ranking(int(rk_int), N_A) for rk_int in best_rks_host[np.where(best_dists_host == kemeny_dist)[0]]]
    )

    return workspace.D_0, kemeny_dist, kemeny_rks


def bbgpu_bitwise_host(
    OM: np.ndarray, init_sol: np.ndarray, init_upper_bound: int, TPB: int, workspace: BbgpuWorkspace = None
) -> tuple[int, int, np.ndarray]:
    """
    Run BBGPU-Bit.

    :param OM: Outranking matrix of the profile (complete rankings, no ties).
    :type OM: np.ndarray[int, int]
    :param init_sol: Initial solution (e.g. the Borda ranking).
    :type init_sol: np.ndarray[int]
    :param init_upper_bound: **Kendall** distance of init_sol to the profile (initial upper bound).
    :type init_upper_bound: int
    :param TPB: Threads per block.
    :type TPB: int
    :param workspace: Optional workspace from ``create_bbgpu_workspace("bitwise", ...)`` to reuse device buffers.
    :type workspace: BbgpuWorkspace, optional
    :return: (initial depth d_0, or None if there is a Condorcet ranking; Kemeny distance; Kemeny rankings found,
        one per row). Each thread keeps only its first best ranking, so with ties the result may be a subset of the
        Kemeny rankings, possibly with repetitions.
    :rtype: tuple[int, int, np.ndarray]
    """
    return _bbgpu_host("bitwise", OM, init_sol, init_upper_bound, TPB, workspace)


def bbgpu_ivm_host(
    OM: np.ndarray, init_sol: np.ndarray, init_upper_bound: int, TPB: int, workspace: BbgpuWorkspace = None
) -> tuple[int, int, np.ndarray]:
    """
    Run BBGPU-IVM.

    :param OM: Outranking matrix of the profile (complete rankings, no ties).
    :type OM: np.ndarray[int, int]
    :param init_sol: Initial solution (e.g. the Borda ranking).
    :type init_sol: np.ndarray[int]
    :param init_upper_bound: **Kendall** distance of init_sol to the profile (initial upper bound).
    :type init_upper_bound: int
    :param TPB: Threads per block.
    :type TPB: int
    :param workspace: Optional workspace from ``create_bbgpu_workspace("ivm", ...)`` to reuse device buffers.
    :type workspace: BbgpuWorkspace, optional
    :return: (initial depth d_0, or None if there is a Condorcet ranking; Kemeny distance; Kemeny rankings found,
        one per row). Each thread keeps only its first best ranking, so with ties the result may be a subset of the
        Kemeny rankings, possibly with repetitions.
    :rtype: tuple[int, int, np.ndarray]
    """
    return _bbgpu_host("ivm", OM, init_sol, init_upper_bound, TPB, workspace)
