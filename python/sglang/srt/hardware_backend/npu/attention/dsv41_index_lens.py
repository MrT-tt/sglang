# SPDX-License-Identifier: Apache-2.0
"""Fused DSV4.1 indexer dispatch length builders for Ascend NPU.

``_dsv41_index_dispatch_metadata`` feeds the QLI/QSLI dispatch builders with
two derived tables per compression ratio: ``seqused_k = kv_lens // ratio`` and
``cmp_residual_k = kv_lens % ratio``.  It also feeds the candidate layer a
per-row visible-block bound derived from positions.  Each of those was its own
tiny elementwise op (plus a dtype cast), so a handful of arithmetic operations
turned into a double-digit number of host dispatches on every forward.

All of them are pure per-row integer arithmetic, so one launch per group
replaces the chains.  Outputs are written into caller-owned buffers: the
callers reuse them across steps, which keeps the allocator off this path.

Input reads are addressed by an explicit stride, so a padded view of a larger
buffer is handled instead of falling back to the elementwise chain.  The
wrappers assert the remaining contract -- output capacity and int32
destinations -- because an undersized buffer would write past its end without
raising.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

_BLOCK = 1024


@triton.jit
def _fill_ratio_lens_kernel(
    kv_ptr,
    ratios_ptr,
    seqused_ptr,
    residual_ptr,
    KV_STRIDE,
    n_rows,
    WITH_RESIDUAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """``seqused[v, i] = kv[i] // ratio[v]`` and the matching remainder."""
    variant = tl.program_id(0)
    off = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n_rows
    kv = tl.load(kv_ptr + off * KV_STRIDE, mask=mask, other=0).to(tl.int32)
    ratio = tl.load(ratios_ptr + variant).to(tl.int32)
    base = variant * n_rows
    tl.store(seqused_ptr + base + off, kv // ratio, mask=mask)
    if WITH_RESIDUAL:
        tl.store(residual_ptr + base + off, kv % ratio, mask=mask)


@triton.jit
def _fill_visible_blocks_kernel(
    pos_ptr,
    out_ptr,
    POS_STRIDE,
    n_rows,
    BLOCK_WIDTH: tl.constexpr,
    TOPK_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """``clamp(floor((pos + width) / width), 1, topk_blocks)`` per row."""
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n_rows
    pos = tl.load(pos_ptr + off * POS_STRIDE, mask=mask, other=0).to(tl.int32)
    blocks = (pos + BLOCK_WIDTH) // BLOCK_WIDTH
    blocks = tl.maximum(blocks, 1)
    blocks = tl.minimum(blocks, TOPK_BLOCKS)
    tl.store(out_ptr + off, blocks, mask=mask)


def fill_ratio_lens(
    kv_lens: torch.Tensor,
    ratios: torch.Tensor,
    seqused: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
) -> None:
    """Fill ``[len(ratios), n]`` seqused (and residual) tables in one launch."""
    n_rows = int(kv_lens.numel())
    n_variants = int(ratios.numel())
    assert seqused.dtype is torch.int32, seqused.dtype
    assert seqused.numel() >= n_variants * n_rows, (
        f"seqused capacity {tuple(seqused.shape)} < ({n_variants}, {n_rows})"
    )
    if residual is not None:
        assert residual.dtype is torch.int32, residual.dtype
        assert residual.numel() >= n_variants * n_rows, (
            f"residual capacity {tuple(residual.shape)} < ({n_variants}, {n_rows})"
        )
    # An empty batch is legal (an idle DP rank) and triton-ascend aborts on a
    # zero-sized grid, so skip the launch instead of issuing one.
    if n_rows == 0 or n_variants == 0:
        return
    _fill_ratio_lens_kernel[(n_variants, triton.cdiv(n_rows, _BLOCK))](
        kv_lens,
        ratios,
        seqused,
        # Never dereferenced when residual is absent: the variant is constexpr.
        seqused if residual is None else residual,
        kv_lens.stride(0),
        n_rows,
        WITH_RESIDUAL=residual is not None,
        BLOCK=_BLOCK,
    )


def fill_visible_blocks(
    positions: torch.Tensor,
    out: torch.Tensor,
    *,
    block_width: int,
    topk_blocks: int,
) -> None:
    """Fill the ``[n, 1]`` int32 visible-block bound the candidate layer reads."""
    n_rows = int(positions.numel())
    assert out.dtype is torch.int32, out.dtype
    assert out.numel() >= n_rows, f"out capacity {tuple(out.shape)} < {n_rows}"
    if n_rows == 0:
        return
    pos = positions.reshape(-1)
    _fill_visible_blocks_kernel[(triton.cdiv(n_rows, _BLOCK),)](
        pos,
        out,
        pos.stride(0),
        n_rows,
        BLOCK_WIDTH=int(block_width),
        TOPK_BLOCKS=int(topk_blocks),
        BLOCK=_BLOCK,
    )
