"""
ME-BBRCW: sequential (CPU) branch and bound for the Kemeny problem (Rico et al., 2023), compiled with Numba.

The search tree is explored depth-first without recursion. Prefixes are pruned with the upper bound, the Condorcet
winner (CW) condition and the Azzini & Munda condition. All the Kemeny rankings of the profile are returned.
"""

import numba as nb
import numpy as np

from .bitmasks import bit_count, ffs_nb, mask_col_sum_nb, mask_to_new_array_nb
from .profiles import get_B_outranking_matrix, kemeny_d_rk_om_without_ties


@nb.njit(cache=True, nogil=True, inline="always")
def make_2d_row(in_array: np.ndarray) -> np.ndarray:
    """
    Convert a 1D numpy array into a 2D numpy array with a single row.

    :param in_array: Input 1D array.
    :type in_array: np.ndarray
    :return: 2D array with a single row.
    :rtype: np.ndarray
    """
    n = in_array.shape[0]

    out_array = np.empty((1, n), dtype=in_array.dtype)

    for i in range(n):
        out_array[0, i] = in_array[i]

    return out_array


@nb.njit(cache=True, nogil=True, inline="always")
def array_append_row(in_array: np.ndarray, new_row: np.ndarray, n: int = 1):
    """
    Append n copies of a row to a 2D numpy array (used to grow the buffer of tied solutions).

    :param in_array: Input 2D array.
    :type in_array: np.ndarray
    :param new_row: Row to append.
    :type new_row: np.ndarray
    :param n: Number of times to append the new row, defaults to 1
    :type n: int, optional
    :return: New array with appended rows
    :rtype: np.ndarray
    """
    out_array = np.empty((in_array.shape[0] + n, in_array.shape[1]), dtype=in_array.dtype)

    out_array[: in_array.shape[0]] = in_array

    for i in range(n):
        out_array[in_array.shape[0] + i] = new_row

    return out_array


@nb.njit(cache=True, nogil=True, inline="always")
def condorcet_winner_bitmask_array(B_OM: np.ndarray, alt_array: np.ndarray) -> int:
    """
    Find the Condorcet winner within a subset of alternatives.

    A Condorcet winner (inside the subset) strictly outranks every other alternative in that subset, i.e. its row
    sum in the Boolean outranking matrix restricted to the subset equals k - 1, where k is the subset size.

    :param B_OM: Boolean outranking matrix (B_OM[i,j] = 1 if i outranks j else 0).
    :type B_OM: np.ndarray[bool, bool]
    :param alt_array: Alternatives of the subset.
    :type alt_array: np.ndarray[int]
    :return: Index of the Condorcet winner, or -1 if none exists.
    :rtype: int
    """
    n_a_mask = alt_array.shape[0]

    for idx in range(n_a_mask):
        i = alt_array[idx]
        wins = 0
        row = B_OM[i]

        for jdx in range(0, idx):
            wins += row[alt_array[jdx]]

            if wins == n_a_mask - 1:
                return i

        for jdx in range(idx + 1, n_a_mask):
            wins += row[alt_array[jdx]]

            if wins == n_a_mask - 1:
                return i

    return -1


@nb.njit(cache=True, nogil=True, inline="always")
def check_cw_and_azzini(OM: np.ndarray, B_OM: np.ndarray, azzini_thresh: int, next_mask: int) -> tuple[int, int]:
    """
    Check the Condorcet winner and Azzini & Munda conditions for the alternatives that can be appended next.

    :param OM: Outranking matrix.
    :type OM: np.ndarray[int, int]
    :param B_OM: Boolean outranking matrix.
    :type B_OM: np.ndarray[bool, bool]
    :param azzini_thresh: Azzini & Munda threshold at the current depth.
    :type azzini_thresh: int
    :param next_mask: Bitmask with the alternatives that can be appended at the current depth.
    :type next_mask: int
    :returns: Bitmask with the alternatives to explore at the current depth; and the index of the Condorcet winner
        if found, otherwise -1.
    :rtype: tuple[int, int]
    """
    N_A = OM.shape[0]
    alt_array = mask_to_new_array_nb(mask=int(next_mask), n_a=N_A)

    ############################
    # CHECK CW (Second pruning condition)
    cw = condorcet_winner_bitmask_array(B_OM=B_OM, alt_array=alt_array)

    # If there is a Condorcet winner, only keep its bit in next_mask
    if cw != -1:
        return 1 << cw, cw
    else:
        ############################
        # CHECK AZZINI CONDITION (Third pruning condition)
        n_a_mask = alt_array.shape[0]
        expl_mask = 0

        for idx in range(n_a_mask):
            alt = alt_array[idx]

            azzini_value = 0
            row = OM[alt]

            for jdx in range(0, idx):
                azzini_value += row[alt_array[jdx]]

            for jdx in range(idx + 1, n_a_mask):
                azzini_value += row[alt_array[jdx]]

            if azzini_value >= azzini_thresh:
                expl_mask |= 1 << alt

        return expl_mask, -1


@nb.njit(cache=True, nogil=True, inline="always")
def kemeny_bb_stackless(OM: np.ndarray, init_sol: np.ndarray, init_upper_bound: int) -> tuple[int, np.ndarray]:
    """
    Execute the ME-BBRCW branch and bound algorithm for the Kemeny problem (iterative, without recursion).

    :param OM: Outranking matrix of the profile (complete rankings, no ties).
    :type OM: np.ndarray[int, int]
    :param init_sol: Initial solution (e.g. the Borda ranking), used to set the initial upper bound.
    :type init_sol: np.ndarray[np.int8]
    :param init_upper_bound: Initial upper bound. For efficiency, the algorithm tracks the Kendall distance
        (equivalent to the Kemeny distance when optimising), so it must be the **Kendall** distance of init_sol.
    :type init_upper_bound: int
    :return: (Kemeny distance of the Kemeny rankings, array with all the Kemeny rankings, one per row)
    :rtype: tuple[int, np.ndarray[np.int8, np.int8]]
    """

    ############################################################################################
    # INITIALIZATIONS BEFORE CHECKING CONDORCET RANKING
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

        return kemeny_d_rk_om_without_ties(rk=cr, outrk_matrix=OM), make_2d_row(in_array=cr)

    ############################################################################################
    # IF NO CONDORCET RANKING, EXECUTE THE BRANCH AND BOUND ALGORITHM

    #######################################################
    # INITIALIZE CONSTANTS AND VARIABLES

    BITMASK_ONES = (1 << N_A) - 1  # All bits set to 1

    # Azzini & Munda thresholds, accessed directly with the length of the current prefix.
    azzini_thresholds = np.array([N_V * (i - 1) / 2 for i in range(N_A, 0, -1)])

    current_depth = 0  # Current depth in the search tree

    remaining_mask = BITMASK_ONES  # Bitmask with the remaining alternatives to be added to the prefix

    upper_bound = init_upper_bound  # Current best Kendall distance (upper bound)
    current_cost = 0  # Current cost (Kendall distance) of the prefix

    # Masks with the alternatives to be appended per depth
    next_masks_depth = np.full(N_A, BITMASK_ONES, dtype=np.int32)

    # Check CW and Azzini for the root node
    next_masks_depth[0], cw = check_cw_and_azzini(
        OM=OM, B_OM=B_OM, azzini_thresh=azzini_thresholds[0], next_mask=next_masks_depth[0]
    )

    deltas_depth = np.zeros(N_A, dtype=np.int32)  # Cost increase per depth

    prefix = np.zeros(N_A, dtype=np.int8)  # Current prefix being considered

    best_rks = make_2d_row(in_array=init_sol).astype(np.int8)  # Best rankings found up to now
    n_sol = 1  # Number of best rankings found up to now

    #######################################################
    # MAIN LOOP: EXPAND NODES UNTIL B&B finishes
    while current_depth >= 0 or next_masks_depth[0] > 0:

        if bit_count(mask=remaining_mask) > 1 and next_masks_depth[current_depth] > 0:
            #######################################################
            # GET NEXT ALTERNATIVE WITH UPPER BOUND

            # Index of next alternative to be appended: first bit set to 1 in next_masks_depth
            next_alt = ffs_nb(int(next_masks_depth[current_depth]))

            mask_0_alt = ~(1 << next_alt)  # Mask with 0 in next_alt position and 1s elsewhere
            next_masks_depth[current_depth] &= mask_0_alt

            # Set index next_alt to 0 in remaining_mask
            remaining_mask &= mask_0_alt

            # Cost increase (delta) of appending next_alt: sum of column next_alt over the remaining alternatives
            delta = mask_col_sum_nb(mat=OM, n_a=N_A, mask=remaining_mask, col_idx=next_alt)

            #######################################################
            # Check pruning condition with upper bound
            if current_cost + delta > upper_bound:
                # Restore the alternative in remaining mask and prune node
                remaining_mask |= 1 << next_alt

            else:
                #######################################################
                # EXPAND CHILD NODES

                # Update current cost and store delta
                current_cost += delta
                deltas_depth[current_depth] = delta

                # Update prefix
                prefix[current_depth] = next_alt

                # Increase depth
                current_depth += 1

                ############################
                # CHECK IF IT IS LEAF NODE
                if current_depth == N_A - 1:
                    # Update solution if better than current best
                    if current_cost < upper_bound:
                        upper_bound = current_cost  # Update upper bound
                        best_rks[0] = prefix.copy()  # Update best ranking
                        best_rks[0, current_depth] = ffs_nb(remaining_mask)
                        n_sol = 1
                    # Store new solution if equal to current best
                    elif current_cost == upper_bound:
                        new_sol = prefix.copy()
                        new_sol[current_depth] = ffs_nb(remaining_mask)

                        # Resize array if needed
                        if n_sol >= best_rks.shape[0]:
                            best_rks = array_append_row(in_array=best_rks, new_row=new_sol, n=2 * n_sol)
                        else:
                            best_rks[n_sol] = new_sol

                        n_sol += 1

                    continue

                ############################
                # CHECK CW AND AZZINI CONDITION

                next_masks_depth[current_depth], cw = check_cw_and_azzini(
                    OM=OM, B_OM=B_OM, azzini_thresh=azzini_thresholds[current_depth], next_mask=remaining_mask
                )

        else:
            #######################################################
            # BACKTRACK TO PREVIOUS NODE

            # Decrease depth
            current_depth -= 1

            # Remove delta of cost
            current_cost -= deltas_depth[current_depth]

            # Restore alternative in remaining_mask (but not in next_masks_depth)
            remaining_mask |= 1 << int(prefix[current_depth])

    kemeny_rk_dist = upper_bound * 2  # Multiply by 2 to get the Kemeny distance from the Kendall distance

    return kemeny_rk_dist, best_rks[:n_sol]
