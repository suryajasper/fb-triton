"""BF16 dense MM on gfx1250, starting from the gfx950 register template.

The grouped tile mapping, clamped input tails, masked K tail and FP32 register
accumulator follow gfx950._register_kernel_impl/_register_matmul_core. The
validated default uses descriptor TDM loads for aligned NT inputs. General
strides and K tails retain the two-stage asynchronous-copy register path.
BASELINE_PLAN retains the one-stage control for paired offline measurements.
Neither path uses bias, split-K or repacking.
"""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from ..._catalog import InvalidInput


@dataclass(frozen=True)
class RegisterPlan:
    block_m: int = 128
    block_n: int = 128
    block_k: int = 64
    group_m: int = 4
    num_warps: int = 4
    num_stages: int = 1


BASELINE_PLAN = RegisterPlan()
REGISTER_TWO_STAGE_PLAN = RegisterPlan(num_stages=2)


@dataclass(frozen=True)
class TDMPlan:
    block_m: int = 128
    block_n: int = 128
    block_k: int = 64
    group_m: int = 4
    num_warps: int = 4
    buffers: int = 2
    xcd_swizzle: bool = False


TDM_PLAN = TDMPlan()
WIDE_K_TDM_PLAN = TDMPlan(block_k=128)
XCD_TDM_PLAN = TDMPlan(block_k=128, xcd_swizzle=True)
DEFAULT_PLAN = XCD_TDM_PLAN
# Explicit experimental selection; the public default changes only after proof.
CANDIDATE_PLAN = XCD_TDM_PLAN


@triton.jit
def _grouped_tile(M: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, GM: tl.constexpr, XCD: tl.constexpr = False):
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BM)
    grid_n = tl.cdiv(N, BN)
    total = grid_m * grid_n
    if XCD and total >= 256 and total % 8 == 0:
        # AITER's tile permutation, followed by the same grouped-M mapping.
        # This changes tile order, not physical workgroup affinity.
        pid = (pid % 8) * (total // 8) + pid // 8
    width = GM * grid_n
    group = pid // width
    height = tl.minimum(grid_m - group * GM, GM)
    return group * GM + pid % height, pid % width // height


@triton.jit
def _register_core(A, B, rows, cols, K: tl.constexpr,
                   SAM: tl.constexpr, SAK: tl.constexpr, SBK: tl.constexpr, SBN: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for step in range(K // BK):
        k = step * BK + kk
        a = tl.load(A + rows[:, None] * SAM + k[None, :] * SAK)
        b = tl.load(B + k[:, None] * SBK + cols[None, :] * SBN)
        acc += tl.dot(a, b, allow_tf32=False, out_dtype=tl.float32)
    if K % BK:
        k = K // BK * BK + kk
        a = tl.load(A + rows[:, None] * SAM + k[None, :] * SAK, k[None, :] < K, other=0)
        b = tl.load(B + k[:, None] * SBK + cols[None, :] * SBN, k[:, None] < K, other=0)
        acc += tl.dot(a, b, allow_tf32=False, out_dtype=tl.float32)
    return acc


@triton.jit
def _register_kernel(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                     SAM: tl.constexpr, SAK: tl.constexpr, SBK: tl.constexpr, SBN: tl.constexpr,
                     SCM: tl.constexpr, SCN: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr):
    pm, pn = _grouped_tile(M, N, BM, BN, GM)
    rows = pm * BM + tl.arange(0, BM)
    cols = pn * BN + tl.arange(0, BN)
    # As in gfx950, edge rows/columns load coordinate zero and are not stored.
    rm = tl.where(rows < M, rows, 0).to(tl.int64)
    rn = tl.where(cols < N, cols, 0).to(tl.int64)
    acc = _register_core(A, B, rm, rn, K, SAM, SAK, SBK, SBN, BM, BN, BK)
    offsets = rows[:, None].to(tl.int64) * SCM + cols[None, :].to(tl.int64) * SCN
    tl.store(C + offsets, acc, (rows[:, None] < M) & (cols[None, :] < N))


def _validate(a, b, out):
    if (a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0] or
            a.dtype != torch.bfloat16 or b.dtype != a.dtype or
            a.device.type != "cuda" or b.device != a.device):
        raise InvalidInput("gfx1250 mm requires matching BF16 CUDA matrices")
    if min(*a.shape, *b.shape) <= 0 or any(s <= 0 for s in (*a.stride(), *b.stride())):
        raise InvalidInput("gfx1250 mm requires positive dimensions and strides")
    if out is not None:
        if (out.shape != (a.shape[0], b.shape[1]) or out.dtype != a.dtype or out.device != a.device or
                out.stride(1) != 1 or out.stride(0) < b.shape[1]):
            raise InvalidInput("gfx1250 mm out requires BF16 [M,N] with non-overlapping row-major rows")
        if torch._C._overlaps(out, a) or torch._C._overlaps(out, b):
            raise InvalidInput("gfx1250 mm out must not overlap an input")


def launch_register(a, b, *, out=None, plan=BASELINE_PLAN):
    """Explicit-plan entry point for correctness-gated offline experiments."""
    _validate(a, b, out)
    if plan not in (BASELINE_PLAN, RegisterPlan(num_stages=2)):
        raise InvalidInput("Only one-stage and two-stage register plans are currently supported")
    m, k = a.shape
    n = b.shape[1]
    if out is None:
        out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    _register_kernel[(triton.cdiv(m, plan.block_m) * triton.cdiv(n, plan.block_n),)](
        a, b, out, m, n, k, *a.stride(), *b.stride(), *out.stride(),
        plan.block_m, plan.block_n, plan.block_k, plan.group_m,
        num_warps=plan.num_warps, num_stages=plan.num_stages)
    return out


def tdm_supported(a, b):
    k = a.shape[1]
    return (a.stride(1) == b.stride(0) == 1 and k >= 128 and k % 64 == 0 and
            a.stride(0) >= k and b.stride(1) >= k and
            a.stride(0) % 8 == b.stride(1) % 8 == 0 and
            a.data_ptr() % 16 == b.data_ptr() % 16 == 0)


def launch_tdm(a, b, *, out=None, plan=TDM_PLAN, allow_fallback=True):
    """Descriptor-load candidate; unsupported layouts use the verified control."""
    _validate(a, b, out)
    if plan not in (TDM_PLAN, WIDE_K_TDM_PLAN, XCD_TDM_PLAN):
        raise InvalidInput("Only fixed two-buffer TDM plans are currently supported")
    if not tdm_supported(a, b):
        if not allow_fallback:
            raise InvalidInput(f"TDM requires aligned K-contiguous A and physical [N,K] B, with K divisible by {plan.block_k}")
        return launch_register(a, b, out=out, plan=REGISTER_TWO_STAGE_PLAN)
    if a.shape[1] % plan.block_k:
        if not allow_fallback:
            raise InvalidInput(f"TDM plan requires K divisible by {plan.block_k}")
        # Retain accepted 64-wide TDM for aligned K that cannot use wide panels.
        return launch_tdm(a, b, out=out, plan=TDM_PLAN, allow_fallback=False)
    if out is None:
        out = torch.empty((a.shape[0], b.shape[1]), device=a.device, dtype=a.dtype)
    from .gfx1250_tdm import launch
    return launch(a, b, out, plan)


def mm(a, b, *, out=None, space="heuristic", invariance=None, b_static=False):
    if space != "heuristic" or (invariance is not None and invariance.needs_bitwise()):
        raise InvalidInput("gfx1250 mm currently supports heuristic space without an invariance specification")
    if isinstance(DEFAULT_PLAN, TDMPlan):
        return launch_tdm(a, b, out=out, plan=DEFAULT_PLAN)
    return launch_register(a, b, out=out, plan=DEFAULT_PLAN)
