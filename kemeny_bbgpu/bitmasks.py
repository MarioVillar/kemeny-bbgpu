"""
CPU (Numba) helpers to operate on bitmasks that encode subsets of alternatives.

Bit i (starting from the right) set to 1 means that alternative i belongs to the subset.
"""

import numba as nb
import numpy as np


@nb.njit(cache=True, nogil=True, inline="always")
def mask_to_new_array_nb(mask: int, n_a: int) -> np.ndarray:
    """
    Convert a bitmask representing a subset of alternatives into an array of indices (ascending order).

    :param mask: Bitmask encoding the subset of alternatives.
    :type mask: int
    :param n_a: Total number of alternatives (to size the output array).
    :type n_a: int
    :return: The array of alternative indices present in the subset (ascending order).
    :rtype: np.ndarray
    """
    count = 0
    for i in range(n_a):
        if (mask >> i) & 1:
            count += 1

    arr = np.empty(count, dtype=np.int64)
    idx = 0
    for i in range(n_a):
        if (mask >> i) & 1:
            arr[idx] = i
            idx += 1

    return arr


@nb.njit(cache=True, nogil=True, inline="always")
def ffs_nb(mask: int) -> int:
    """
    Find the (0-based) position of the least significant bit set to 1 in a non-zero bitmask.

    :param mask: Non-zero bitmask.
    :type mask: int
    :return: The index (0-based) of the lowest set bit.
    :rtype: int
    """
    i = 0
    while (mask & 1) == 0:
        mask >>= 1
        i += 1
    return i


@nb.njit(cache=True, nogil=True, inline="always")
def bit_count(mask: int) -> int:
    """
    Count the number of bits set to 1 in a bitmask.

    :param mask: Bitmask.
    :type mask: int
    :return: Number of set bits.
    :rtype: int
    """
    c = 0
    while mask:
        mask &= mask - 1
        c += 1
    return c


@nb.njit(cache=True, nogil=True, inline="always")
def mask_col_sum_nb(mat: np.ndarray, n_a: int, mask: int, col_idx: int) -> int:
    """
    Compute the sum of a matrix column restricted to the rows in a bitmask subset.

    Equivalent to ``sum(mat[i, col_idx] for i in subset)``.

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
    total = 0
    col_view = mat[:, col_idx]

    for i in range(n_a):
        if (mask >> i) & 1:
            total += col_view[i]

    return total
