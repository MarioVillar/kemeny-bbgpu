"""
Profile utilities: outranking matrices, Kendall/Kemeny distances and the initial solution of the B&B algorithms.

Rankings are complete (no ties) and encoded as arrays where position ``i`` holds the alternative ranked i-th.
A profile is given as an array of shape (n_unique_rankings, n_a) together with the number of votes of each ranking.
"""

import numba as nb
import numpy as np


def get_outranking_matrix(rankings: np.ndarray, votes: np.ndarray = None) -> np.ndarray:
    """
    Compute the outranking matrix O of a profile, where O[i, j] is the number of voters preferring a_i over a_j.

    :param rankings: Rankings of the profile, of shape (n_unique_rankings, n_a).
    :type rankings: np.ndarray[int, int]
    :param votes: Number of votes of each ranking, of shape (n_unique_rankings,). Defaults to one vote each.
    :type votes: np.ndarray[int], optional
    :return: Outranking matrix of shape (n_a, n_a).
    :rtype: np.ndarray[np.int32, np.int32]
    """
    rankings = np.asarray(rankings)
    n_rks, n_a = rankings.shape
    votes = np.ones(n_rks, dtype=np.int64) if votes is None else np.asarray(votes)

    # positions[r, a] = position of alternative a in ranking r
    positions = np.argsort(rankings, axis=1)

    om = np.zeros((n_a, n_a), dtype=np.int64)
    for r in range(n_rks):
        om += votes[r] * (positions[r][:, None] < positions[r][None, :])

    return om.astype(np.int32)


@nb.njit(cache=True, nogil=True, inline="always")
def get_B_outranking_matrix(outrk_matrix: np.ndarray) -> np.ndarray:
    """
    Compute the Boolean outranking matrix BO, where BO[i, j] = 1 if a_i beats a_j by strict majority, 0 otherwise.

    :param outrk_matrix: Outranking matrix of shape (n_a, n_a).
    :type outrk_matrix: np.ndarray[int, int]
    :return: Boolean outranking matrix of shape (n_a, n_a).
    :rtype: np.ndarray[np.int8, np.int8]
    """
    return (outrk_matrix > outrk_matrix.T).astype(np.int8)


@nb.njit(cache=True, nogil=True, inline="always")
def kendall_d_rk_om_without_ties(rk: np.ndarray, outrk_matrix: np.ndarray) -> int:
    """
    Compute the Kendall distance between a ranking and a profile given by its outranking matrix (no ties).

    The distance is ``sum_{i < j} outrk_matrix[rk[j], rk[i]]``, i.e. the number of pairwise disagreements.

    :param rk: The ranking (permutation of alternatives) as an array of indices.
    :type rk: np.ndarray[int]
    :param outrk_matrix: Outranking matrix representing the profile.
    :type outrk_matrix: np.ndarray[int,int]
    :return: Kendall distance between rk and the profile represented by outrk_matrix.
    :rtype: int
    """
    n_a = rk.shape[0]
    dist = 0

    for i in range(n_a):
        alt_i = rk[i]
        for j in range(i + 1, n_a):
            alt_j = rk[j]
            dist += outrk_matrix[alt_j, alt_i]

    return dist


@nb.njit(cache=True, nogil=True, inline="always")
def kemeny_d_rk_om_without_ties(rk: np.ndarray, outrk_matrix: np.ndarray) -> int:
    """
    Compute the Kemeny distance between a ranking and a profile given by its outranking matrix (no ties).

    The Kemeny distance is twice the Kendall distance: ``2 * sum_{i < j} outrk_matrix[rk[j], rk[i]]``.

    :param rk: The ranking (permutation of alternatives) as an array of indices.
    :type rk: np.ndarray[int]
    :param outrk_matrix: Outranking matrix representing the profile.
    :type outrk_matrix: np.ndarray[int,int]
    :return: Kemeny distance between rk and the profile represented by outrk_matrix.
    :rtype: int
    """
    return 2 * kendall_d_rk_om_without_ties(rk=rk, outrk_matrix=outrk_matrix)


def get_borda_ranking(rankings: np.ndarray, votes: np.ndarray = None) -> np.ndarray:
    """
    Compute the Borda ranking of a profile. An alternative in position p receives n_a - 1 - p points.

    :param rankings: Rankings of the profile, of shape (n_unique_rankings, n_a).
    :type rankings: np.ndarray[int, int]
    :param votes: Number of votes of each ranking. Defaults to one vote each.
    :type votes: np.ndarray[int], optional
    :return: Borda ranking (alternatives sorted by decreasing Borda score).
    :rtype: np.ndarray[np.int8]
    """
    rankings = np.asarray(rankings)
    n_rks, n_a = rankings.shape
    votes = np.ones(n_rks, dtype=np.int64) if votes is None else np.asarray(votes)

    positions = np.argsort(rankings, axis=1)
    scores = ((n_a - 1 - positions) * votes[:, None]).sum(axis=0)

    return np.argsort(-scores, kind="stable").astype(np.int8)


@nb.njit(cache=True, nogil=True, inline="always")
def get_om_colsums(om: np.ndarray) -> np.ndarray:
    """
    OM-colsums ranking: iteratively append the remaining alternative with minimum column sum of the outranking
    matrix restricted to the remaining alternatives (i.e. the one with fewest pairwise defeats).

    :param om: Outranking matrix.
    :type om: np.ndarray[int, int]
    :return: Consensus ranking.
    :rtype: np.ndarray[int]
    """
    n_a = om.shape[0]

    final_rk = np.empty(n_a, dtype=np.int64)
    used = np.zeros(n_a, dtype=np.uint8)  # 0 = not used, 1 = used

    for pos in range(n_a):
        min_sum = -1
        min_alt = -1

        for j in range(n_a):
            if used[j]:
                continue

            col_sum = 0
            for i in range(n_a):
                if not used[i]:
                    col_sum += om[i, j]

            if min_alt == -1 or col_sum < min_sum:
                min_sum = col_sum
                min_alt = j

        final_rk[pos] = min_alt
        used[min_alt] = 1

    return final_rk


def get_initial_solution(om: np.ndarray, rankings: np.ndarray, votes: np.ndarray = None) -> tuple[np.ndarray, int]:
    """
    Compute the initial solution and the initial upper bound of the B&B algorithms.

    The Borda ranking and the OM-colsums ranking are computed, and the one closest to the profile is returned
    together with its **Kendall** distance, which is the upper bound expected by the B&B algorithms (they work with
    Kendall distances internally and return Kemeny distances, i.e. twice the Kendall distance).

    :param om: Outranking matrix.
    :type om: np.ndarray[int, int]
    :param rankings: Rankings of the profile, of shape (n_unique_rankings, n_a).
    :type rankings: np.ndarray[int, int]
    :param votes: Number of votes of each ranking. Defaults to one vote each.
    :type votes: np.ndarray[int], optional
    :return: (initial solution, Kendall distance of the initial solution to the profile)
    :rtype: tuple[np.ndarray[np.int8], int]
    """
    borda_rk = get_borda_ranking(rankings=rankings, votes=votes)
    borda_dist = kendall_d_rk_om_without_ties(rk=borda_rk, outrk_matrix=om)

    om_colsums_rk = get_om_colsums(om=om).astype(np.int8)
    om_colsums_dist = kendall_d_rk_om_without_ties(rk=om_colsums_rk, outrk_matrix=om)

    if borda_dist < om_colsums_dist:
        return borda_rk, int(borda_dist)

    return om_colsums_rk, int(om_colsums_dist)
