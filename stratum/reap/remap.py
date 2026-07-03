"""Expert-index remapping helpers for REAP plans."""

from __future__ import annotations


def build_router_remap(keep_experts: list[int]) -> dict[str, int]:
    """Map old expert index strings to new dense expert indices."""

    return {str(old): new for new, old in enumerate(keep_experts)}


def dropped_experts(num_experts: int, keep_experts: list[int]) -> list[int]:
    keep = set(keep_experts)
    return [idx for idx in range(num_experts) if idx not in keep]
