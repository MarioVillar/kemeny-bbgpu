"""
CUDA device functions shared by the GPU kernels (BFGPU, BBGPU-Bit and BBGPU-IVM).
"""

import numba as nb
from numba import cuda


@cuda.jit(device=True, inline=True)
def mask_col_sum(mat, n_a: int, mask: int, col_idx: int) -> int:
    """
    Compute the sum of a matrix column restricted to the rows in a bitmask subset.

    Equivalent to: sum(mat[i, col_idx] for i in subset), but avoids building an intermediate list/array of indices.

    :param mat: Square outranking (or weighted) matrix.
    :type mat: np.ndarray[int,int]
    :param n_a: Number of alternatives (rows of the matrix).
    :type n_a: int
    :param mask: Bitmask encoding the subset of row indices.
    :type mask: int
    :param col_idx: Column index to sum over.
    :type col_idx: int
    :return: Sum of mat[row, col_idx] for all rows in the subset.
    :rtype: int
    """
    total = nb.uint32(0)

    for i in range(n_a):
        # Branchless accumulation helps reduce divergence across threads.
        total += mat[i, col_idx] * ((mask >> i) & nb.uint32(1))

    return total


@cuda.jit(device=True, inline=True)
def check_cw_and_azzini(OM, B_OM, azzini_thresh: int, next_mask: int) -> tuple[int, int]:
    """
    Check Condorcet winner and Azzini & Munda conditions at a given depth, in CUDA device code.

    A Condorcet winner (inside the subset) is an alternative that strictly outranks every other alternative in that
    subset. In a boolean outranking matrix B_OM, this means its restricted row sum equals (k - 1), where k is the
    subset size. This function scans each candidate and early-exits when a winner is found.

    The Azzini & Munda condition is checked by computing the sum of the pairwise comparisons for each alternative
    against the others in the subset. If this sum is greater than or equal to the Azzini threshold, the alternative
    is added to the expl_mask, which encodes the alternatives that should be explored at the next depth.

    :param OM: Outranking matrix (OM[i,j] = number of votes preferring i over j).
    :param B_OM: Boolean outranking matrix (B_OM[i,j] = 1 if i outranks j else 0).
    :param azzini_thresh: Azzini & Munda threshold for pruning.
    :type azzini_thresh: int
    :param next_mask: Bitmask with the alternatives to be appended at the current depth.
    :type next_mask: int
    :returns: Bitmask with the alternatives to be appended at the current depth; and the index of the Condorcet
        winner if found, otherwise -1.
    :rtype: tuple[int, int]
    """
    n_a = OM.shape[0]

    # Size of the subset: a Condorcet winner beats the other n_active - 1 alternatives
    n_active = cuda.popc(nb.uint32(next_mask))

    # expl_mask stores alternatives fulfilling Azzini criteria
    expl_mask = nb.uint32(0)

    # Single pass over active alternatives: compute both CW and Azzini criteria
    for alt in range(n_a):
        if ((next_mask >> nb.uint32(alt)) & nb.uint32(1)) == 0:
            continue

        azzini_value = nb.uint32(0)  # Azzini value
        wins = nb.uint32(0)  # Number of pairwise victories

        for j in range(0, alt):
            # Only account for alternatives still active in next_mask
            in_mask = (next_mask >> nb.uint32(j)) & nb.uint32(1)
            azzini_value += OM[alt, j] * in_mask
            wins += B_OM[alt, j] * in_mask

        for j in range(alt + 1, n_a):
            # Only account for alternatives still active in next_mask
            in_mask = (next_mask >> nb.uint32(j)) & nb.uint32(1)
            azzini_value += OM[alt, j] * in_mask
            wins += B_OM[alt, j] * in_mask

        # Condorcet winner inside subset: wins against all other active alternatives
        if wins == n_active - 1:
            # If CW exists, keep only that branch. Otherwise, return Azzini-pruned mask
            return nb.uint32(1) << alt, alt

        # Azzini filter: keep alternatives above threshold for exploration
        if azzini_value >= azzini_thresh:
            expl_mask |= nb.uint32(1) << alt

    return expl_mask, nb.int32(-1)
