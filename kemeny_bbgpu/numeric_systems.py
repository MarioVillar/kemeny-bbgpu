"""
Factorial number system (Lehmer code) utilities used to encode complete rankings as integers.

A ranking is a 1D array where position ``i`` holds the index of the alternative ranked in the i-th position,
e.g. ``[2, 0, 1]`` represents ``a_2 > a_0 > a_1``. Its factoradic index is its lexicographic rank among the
``n_a!`` permutations of ``0..n_a-1``.
"""

import numba as nb
import numpy as np


@nb.njit(cache=True, nogil=True, inline="always")
def factorial(n: int) -> int:
    """
    Compute the factorial of n (n!) iteratively to avoid recursion issues with numba.

    :param n: non-negative integer to compute the factorial of
    :type n: int
    :return: factorial of n
    :rtype: int
    """
    if n == 0 or n == 1:
        return 1
    result = 1
    for i in range(2, n + 1):
        result *= i
    return result


@nb.njit(cache=True, nogil=True, inline="always")
def partial_permutations_count(n_a: int, k: int) -> int:
    """
    Compute the number of partial permutations of size k from n_a elements, P(k, n_a) = n_a! / (n_a - k)!.

    :param n_a: number of alternatives
    :type n_a: int
    :param k: size of the partial permutation
    :type k: int
    :return: number of partial permutations of size k from n_a elements
    :rtype: int
    """
    if k > n_a:
        return 0
    count = 1
    for i in range(n_a - k + 1, n_a + 1):
        count *= i
    return count


@nb.njit(cache=True, nogil=True, inline="always")
def from_int_to_ranking(rk_idx: int, n_a: int) -> np.ndarray:
    """
    Convert an integer rank into its ranking (permutation) using Lehmer/factoradic decoding.

    :param rk_idx: Integer representation (lexicographic index) of the ranking.
    :type rk_idx: int
    :param n_a: Number of alternatives (permutation size).
    :type n_a: int

    :return: Ranking corresponding to ``rk_idx`` as a permutation of ``0..n_a-1``.
    :rtype: np.ndarray
    :raises ValueError: If ``n_a`` is not positive or ``rk_idx`` is outside ``[0, n_a! - 1]``.
    """
    if n_a <= 0:
        raise ValueError("n_a must be a positive integer.")

    total = factorial(n_a)
    if rk_idx < 0 or rk_idx >= total:
        raise ValueError("rk_idx out of valid range for n_a.")

    # Direct Lehmer unranking using bitmask of available alternatives.
    available_mask = (1 << n_a) - 1
    ranking = np.empty(n_a, dtype=np.uint8)

    for i in range(n_a):
        block = factorial(n_a - i - 1)

        c = rk_idx // block
        rk_idx = rk_idx % block

        # Select c-th available alternative in ascending order.
        count = 0
        for bit in range(n_a):
            if (available_mask >> bit) & 1:
                if count == c:
                    ranking[i] = bit
                    available_mask ^= 1 << bit
                    break
                count += 1

    return ranking


def ranking_to_factoradic_and_int(rk: np.ndarray) -> tuple[np.ndarray, int]:
    """
    Compute the Lehmer (factoradic) code and the integer rank of a permutation.

    Complexity: O(n log n) using a Fenwick (Binary Indexed) Tree.

    :param rk: Permutation of 0..n-1 as a 1-D NumPy array.
    :type rk: np.ndarray[int]
    :return: (lehmer_code, rank)
    :rtype: tuple[np.ndarray[int], int]
    :raises ValueError: If the input is not a valid permutation.
    """
    rk = np.asarray(rk)
    if rk.ndim != 1:
        raise ValueError("rk must be a 1-D array")
    n = rk.size
    if n == 0:
        return np.array([], dtype=int), 0
    if rk.dtype.kind not in {"i", "u"}:
        raise ValueError("rk must contain integers")
    if np.min(rk) != 0 or np.max(rk) != n - 1 or len(np.unique(rk)) != n:
        raise ValueError("rk must be a permutation of 0..n-1")

    # Fenwick tree for counts of remaining elements
    ft = [0] * (n + 1)

    def add(i: int, v: int = 1):
        i += 1
        while i <= n:
            ft[i] += v
            i += i & -i

    def prefix_sum(i: int) -> int:
        if i < 0:
            return 0
        s = 0
        i += 1
        while i > 0:
            s += ft[i]
            i -= i & -i
        return s

    # Initialise all positions as available (frequency 1)
    for idx in range(n):
        add(idx, 1)

    code_list = [0] * n
    # For each element, count how many unused smaller elements remain
    for pos, value in enumerate(rk):
        code_list[pos] = prefix_sum(int(value) - 1)
        add(int(value), -1)  # remove this value

    # Rank from Lehmer code: rank = sum code[i] * (n-1-i)!
    fact = [1] * (n + 1)
    for k in range(2, n + 1):
        fact[k] = fact[k - 1] * k

    rank = 0
    for i, c in enumerate(code_list):
        rank += c * fact[n - 1 - i]

    return np.asarray(code_list, dtype=int), rank
