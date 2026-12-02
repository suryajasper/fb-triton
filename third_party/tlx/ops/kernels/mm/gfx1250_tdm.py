"""Two-buffer descriptor-load path for aligned BF16 NT dense MM.

Keep geometry and output stores identical to the register control. Descriptor
loads select the existing WMMA-compatible LDS layout through TLX propagation.
Transfers are posted separately; fused posting, L2 hints, clusters and a TDM
epilogue are independent future experiments.
"""

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from .gfx1250 import _grouped_tile


@triton.jit
def _issue(a_desc, b_desc, a_buf, b_buf, slot, m, n, k):
    tlx.async_amd_descriptor_load(a_desc, tlx.local_view(a_buf, slot), [m, k], clamp_bounds=True)
    tlx.async_amd_descriptor_load(b_desc, tlx.local_view(b_buf, slot), [n, k], clamp_bounds=True)


@triton.jit
def _consume(a_buf, b_buf, slot, acc):
    a = tlx.local_load(tlx.local_view(a_buf, slot))
    b = tlx.local_load(tlx.local_trans(tlx.local_view(b_buf, slot)))
    return tl.dot(a, b, acc, allow_tf32=False, out_dtype=tl.float32)


@triton.jit
def _tdm_kernel(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                SAM: tl.constexpr, SBN: tl.constexpr, SCM: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr, XCD: tl.constexpr):
    pm, pn = _grouped_tile(M, N, BM, BN, GM, XCD)
    m, n = pm * BM, pn * BN
    a_desc = tl.make_tensor_descriptor(A, [M, K], [SAM, 1], [BM, BK])
    # B is the logical transpose view of physical [N,K] model weights.
    b_desc = tl.make_tensor_descriptor(B, [N, K], [SBN, 1], [BN, BK])
    a_buf = tlx.local_alloc((BM, BK), tl.bfloat16, 2)
    b_buf = tlx.local_alloc((BN, BK), tl.bfloat16, 2)
    acc = tl.zeros((BM, BN), tl.float32)
    _issue(a_desc, b_desc, a_buf, b_buf, 0, m, n, 0)
    for step in range(K // BK - 1):
        _issue(a_desc, b_desc, a_buf, b_buf, (step + 1) % 2, m, n, (step + 1) * BK)
        # Completion is per issuing wave. The handoff makes it visible to all
        # consumers before they load the older slot.
        tlx.async_amd_descriptor_wait(2)
        tlx.workgroup_barrier()
        acc = _consume(a_buf, b_buf, step % 2, acc)
        # Every consumer must finish before a future iteration refills this slot.
        tlx.workgroup_barrier()
    tlx.async_amd_descriptor_wait(0)
    tlx.workgroup_barrier()
    acc = _consume(a_buf, b_buf, (K // BK - 1) % 2, acc)
    rows = m + tl.arange(0, BM)
    cols = n + tl.arange(0, BN)
    offsets = rows[:, None].to(tl.int64) * SCM + cols[None, :].to(tl.int64)
    tl.store(C + offsets, acc, (rows[:, None] < M) & (cols[None, :] < N))


def launch(a, b, out, plan):
    m, k = a.shape
    n = b.shape[1]
    _tdm_kernel[(triton.cdiv(m, plan.block_m) * triton.cdiv(n, plan.block_n),)](
        a, b, out, m, n, k, a.stride(0), b.stride(1), out.stride(0),
        plan.block_m, plan.block_n, plan.block_k, plan.group_m, plan.xcd_swizzle,
        num_warps=plan.num_warps, num_stages=1)
    return out
