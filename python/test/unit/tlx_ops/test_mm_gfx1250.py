"""Correctness gates for every gfx1250 dense-MM ladder revision."""

import pytest
import torch
from triton._internal_testing import is_hip_cdna5
from triton.tlx.ops import InvalidInput, mm

from mm_test_utils import run_mm_case

pytestmark = pytest.mark.skipif(not is_hip_cdna5(), reason="Requires gfx1250")


@pytest.fixture(autouse=True, params=[1, 2, "tdm", "wide-k", "xcd"], ids=["baseline", "two-stages", "tdm", "wide-k", "xcd"])
def register_plan(request, monkeypatch):
    from triton.tlx.ops.kernels.mm import gfx1250
    plans = {1: gfx1250.BASELINE_PLAN, 2: gfx1250.REGISTER_TWO_STAGE_PLAN,
             "tdm": gfx1250.TDM_PLAN, "wide-k": gfx1250.WIDE_K_TDM_PLAN, "xcd": gfx1250.XCD_TDM_PLAN}
    monkeypatch.setattr(gfx1250, "DEFAULT_PLAN", plans[request.param])


@pytest.mark.parametrize("m,n,k", [(1, 1, 1), (17, 129, 65), (129, 257, 131), (256, 256, 128), (17, 129, 128), (129, 257, 256), (129, 257, 192)])
@pytest.mark.parametrize("a_column,b_column", [(False, False), (False, True), (True, False), (True, True)])
def test_mm_tails_and_layouts(m, n, k, a_column, b_column):
    # Pad the leading dimension as well as testing both major orders.
    astrides = (1, m + 8) if a_column else (k + 8, 1)
    bstrides = (1, k + 8) if b_column else (n + 8, 1)
    run_mm_case("gfx1250", m, n, k, astrides, bstrides, "bf16", allow_decline=False)


@pytest.mark.parametrize("k", [128, 131])
@pytest.mark.parametrize("pattern", ["integer", "zero", "cancellation"])
def test_mm_out_graph_and_stream(pattern, k):
    m, n = 129, 257
    a = torch.randint(-2, 3, (m, k), device="cuda").to(torch.bfloat16)
    b = torch.randint(-2, 3, (n, k), device="cuda").to(torch.bfloat16).T
    if pattern == "zero":
        a.zero_()
    elif pattern == "cancellation":
        a[:, 1::2] = -a[:, :-1:2]
        b[1::2] = b[:-1:2]
        a[:, -1] = 0
    reference = (a.float() @ b.float()).to(a.dtype)
    # Integer inputs keep all partial sums exact and expose missing tail terms.
    storage = torch.full((m, n + 8), float("nan"), device="cuda", dtype=a.dtype)
    out = storage[:, :n]
    assert mm(a, b, out=out) is out
    torch.testing.assert_close(out, reference, atol=0, rtol=0)
    assert torch.isnan(storage[:, n:]).all()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        stream_out = mm(a, b)
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(stream_out, reference, atol=0, rtol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mm(a, b, out=out)
    out.zero_()
    graph.replay()
    torch.testing.assert_close(out, reference, atol=0, rtol=0)


@pytest.mark.parametrize("bad", ["overlap", "dtype", "out_columns", "empty", "space"])
def test_mm_rejects_invalid_input(bad):
    a = torch.ones((128, 128), device="cuda", dtype=torch.bfloat16)
    b = a.clone()
    with pytest.raises(InvalidInput):
        if bad == "overlap":
            mm(a, b, out=a)
        elif bad == "dtype":
            mm(a.float(), b.float())
        elif bad == "out_columns":
            mm(a, b, out=torch.empty((128, 256), device=a.device, dtype=a.dtype)[:, ::2])
        elif bad == "empty":
            mm(a[:0], b)
        else:
            mm(a, b, space="full")


@pytest.mark.parametrize("m,n,k", [(1, 1, 128), (17, 129, 128), (129, 257, 256),
                                          (513, 8065, 128), (513, 8193, 128),
                                          (129, 385, 128), (1025, 4097, 128)])
def test_tdm_direct_dispatch_correctness(m, n, k):
    from triton.tlx.ops.kernels.mm import gfx1250
    a = torch.randint(-2, 3, (m, k), device="cuda").to(torch.bfloat16)
    weight = torch.randint(-2, 3, (n, k), device="cuda").to(torch.bfloat16)
    b = weight.T
    assert gfx1250.tdm_supported(a, b)
    plan = gfx1250.DEFAULT_PLAN if isinstance(gfx1250.DEFAULT_PLAN, gfx1250.TDMPlan) else gfx1250.TDM_PLAN
    # NaN initialization exposes missing/duplicated tile ownership.
    out = torch.full((m, n), float("nan"), device=a.device, dtype=a.dtype)
    gfx1250.launch_tdm(a, b, out=out, plan=plan, allow_fallback=False)
    torch.testing.assert_close(out, (a.float() @ b.float()).to(a.dtype), atol=0, rtol=0)
