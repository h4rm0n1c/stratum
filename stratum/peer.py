"""Policy for direct GPU-to-GPU (CUDA peer) copies.

PyTorch enables CUDA peer access the first time it copies between two GPUs
that report ``cudaDeviceCanAccessPeer``, so any ``tensor.to("cuda:N")`` across
GPUs becomes a peer DMA. On some hosts the driver reports peer capability but
peer DMA does not work. The known case is an IOMMU in translation mode
(no ``iommu=pt``), where peer traffic faults (AMD-Vi ``IO_PAGE_FAULT``,
Xid 31) and can leave the GPUs needing a node reboot (Xid 154).

``STRATUM_P2P`` controls this, and ``scripts/train.py --p2p`` sets it:

- ``auto`` (default): use peer copies only when the driver reports access in
  both directions and neither GPU sits behind a translating IOMMU.
- ``off``: never copy GPU to GPU directly; stage through host memory.
- ``on``: use peer copies whenever the driver reports access.

Every cross-GPU move in Stratum goes through :func:`to_device` or
:class:`stratum.host_staging.HostStagingPool`, which both follow this policy.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional

import torch

ENV_VAR = "STRATUM_P2P"
MODES = ("auto", "on", "off")
_TRANSLATING_IOMMU_TYPES = ("DMA", "DMA-FQ")


def p2p_mode() -> str:
    mode = os.environ.get(ENV_VAR, "auto").strip().lower() or "auto"
    if mode not in MODES:
        raise ValueError(f"{ENV_VAR}={mode!r}; expected one of {', '.join(MODES)}")
    return mode


def pci_address(device: int) -> Optional[str]:
    """sysfs PCI address (``0000:01:00.0``) of a CUDA device, if known."""
    try:
        props = torch.cuda.get_device_properties(device)
        return f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
    except (AttributeError, RuntimeError, AssertionError):
        return None


@lru_cache(maxsize=None)
def iommu_translation_type(device: int) -> Optional[str]:
    """IOMMU group type for *device* when it translates DMA, else ``None``.

    ``identity`` (passthrough, ``iommu=pt``) and hosts without an IOMMU
    return ``None``.
    """
    address = pci_address(device)
    if address is None:
        return None
    try:
        with open(f"/sys/bus/pci/devices/{address}/iommu_group/type", encoding="ascii") as fh:
            kind = fh.read().strip()
    except OSError:
        return None
    return kind if kind in _TRANSLATING_IOMMU_TYPES else None


def _driver_peer_access(src: int, dst: int) -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.can_device_access_peer(src, dst)
                    and torch.cuda.can_device_access_peer(dst, src))
    except (RuntimeError, AssertionError):
        return False


@lru_cache(maxsize=None)
def _decide(src: int, dst: int, mode: str) -> tuple[bool, str]:
    if src == dst:
        return True, "same_device"
    if mode == "off":
        return False, f"{ENV_VAR}=off"
    if not _driver_peer_access(src, dst):
        return False, "no_driver_peer_access"
    if mode == "on":
        return True, f"{ENV_VAR}=on"
    translating = {d: iommu_translation_type(d) for d in (src, dst)}
    translating = {d: t for d, t in translating.items() if t}
    if translating:
        detail = ", ".join(f"cuda:{d} iommu_group type {t}" for d, t in translating.items())
        return False, f"iommu_translation ({detail})"
    return True, "driver_peer_access"


_logged: set[tuple[int, int]] = set()


def peer_copy_allowed(src: int, dst: int) -> bool:
    """Whether Stratum may copy directly from GPU *src* to GPU *dst*."""
    allowed, reason = _decide(int(src), int(dst), p2p_mode())
    key = (int(src), int(dst))
    if key not in _logged and src != dst:
        _logged.add(key)
        from stratum.utils import log_event
        log_event("peer_copy_policy", src=int(src), dst=int(dst),
                  peer=allowed, reason=reason)
    return allowed


def reset_peer_policy() -> None:
    """Forget cached decisions (tests, or after changing ``STRATUM_P2P``)."""
    _decide.cache_clear()
    iommu_translation_type.cache_clear()
    _logged.clear()


def _cuda_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def to_device(tensor: torch.Tensor, device, non_blocking: bool = True) -> torch.Tensor:
    """``tensor.to(device)`` that stages GPU-to-GPU copies through host memory
    when peer copies are not allowed. Autograd flows through both legs."""
    device = torch.device(device)
    if (tensor.device.type == "cuda" and device.type == "cuda"):
        src, dst = _cuda_index(tensor.device), _cuda_index(device)
        if src != dst and not peer_copy_allowed(src, dst):
            # The D2H leg is synchronous, so the host copy is complete before
            # the H2D leg is enqueued on the destination's current stream.
            return tensor.to("cpu").to(device, non_blocking=non_blocking)
    return tensor.to(device, non_blocking=non_blocking)
