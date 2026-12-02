"""Full FP32 and independent CPU FP64 checks for BF16 GEMM experiments."""


def validate_outputs(torch, a, weight, outputs):
    """Return per-provider error metrics; raise before timing on any failure."""
    m, k = a.shape
    n = weight.shape[0]
    reference = a.float() @ weight.T.float()
    ref_rms = reference.square().mean().sqrt().item()
    ref_peak = reference.abs().max().item()
    rows = torch.tensor([0, m // 2, m - 1], device=a.device)
    cols = torch.tensor([0, n // 2, n - 1], device=a.device)
    expected64 = a[rows].double().cpu() @ weight[cols].double().cpu().T
    torch.testing.assert_close(reference[rows][:, cols].double().cpu(), expected64,
                               atol=.02, rtol=1e-4)
    metrics = {}
    for provider, out in outputs.items():
        if out.shape != (m, n) or out.dtype != torch.bfloat16 or out.device != a.device:
            raise RuntimeError(f'{provider}: invalid output contract')
        if not torch.isfinite(out).all().item():
            raise RuntimeError(f'{provider}: nonfinite output')
        error = (out.float() - reference).abs()
        rms = error.square().mean().sqrt().item()
        peak = error.max().item()
        nrmse = rms / max(ref_rms, 1e-30)
        scaled_peak = peak / max(ref_peak, 1e-30)
        if nrmse > .008 or scaled_peak > .02:
            raise RuntimeError(f'{provider}: nrmse={nrmse}, scaled_peak={scaled_peak}')
        metrics[provider] = dict(correctness='passed', max_abs_error=peak,
                                 rms_error=rms, reference_rms=ref_rms,
                                 normalized_rms_error=nrmse, scaled_max_error=scaled_peak,
                                 tolerance=dict(nrmse=.008, scaled_peak=.02))
    return metrics
