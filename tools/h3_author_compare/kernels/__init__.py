"""Dedicated H3 attention kernels with explicit, reusable sparse plans."""

from .block_sparse import SparsePlan, prepare_plan, reference_attention, sparse_attention

__all__ = ["SparsePlan", "prepare_plan", "reference_attention", "sparse_attention"]
