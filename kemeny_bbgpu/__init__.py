"""
Exact algorithms for the Kemeny rank aggregation problem.

- ME-BBRCW (CPU branch and bound, state of the art): ``kemeny_bb_stackless``
- BFGPU (GPU brute force, state of the art): ``gpu_brute_host``
- BBGPU-Bit (GPU branch and bound, bitmask state): ``bbgpu_bitwise_host``
- BBGPU-IVM (GPU branch and bound, IVM state): ``bbgpu_ivm_host``

The CPU algorithm and the profile utilities can be imported without a CUDA-capable GPU.
"""

from .me_bbrcw import kemeny_bb_stackless
from .profiles import (
    get_B_outranking_matrix,
    get_borda_ranking,
    get_initial_solution,
    get_om_colsums,
    get_outranking_matrix,
    kemeny_d_rk_om_without_ties,
    kendall_d_rk_om_without_ties,
)

__all__ = [
    "kemeny_bb_stackless",
    "get_B_outranking_matrix",
    "get_borda_ranking",
    "get_initial_solution",
    "get_om_colsums",
    "get_outranking_matrix",
    "kemeny_d_rk_om_without_ties",
    "kendall_d_rk_om_without_ties",
]
