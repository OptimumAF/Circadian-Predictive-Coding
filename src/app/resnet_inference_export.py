"""Project observed forward work into a single ResNet trial or seed row."""

from src.app.resnet50_benchmark import ModelDevelopmentReport, ModelSpeedReport


def inference_fields(
    report: ModelDevelopmentReport | ModelSpeedReport,
) -> dict[str, float | int | list[int] | str | None]:
    """Preserve missing work and batch order without reading requested counts or labels."""
    work = report.inference_work
    median = report.inference_latency_p50_ms
    seconds = report.inference_seconds
    return {
        "inference_latency_mean_ms": float(report.inference_latency_mean_ms),
        "inference_latency_p50_ms": float(median) if median is not None else None,
        "inference_latency_p95_ms": float(report.inference_latency_p95_ms),
        "inference_samples_per_second": float(report.inference_samples_per_second),
        "inference_seconds": float(seconds) if seconds is not None else None,
        "inference_cached_batches": work.cached_batches if work else None,
        "inference_warmup_batches": work.warmup_batches if work else None,
        "inference_measured_batches": work.measured_batches if work else None,
        "inference_measured_samples": work.measured_samples if work else None,
        "inference_batch_sizes": list(work.batch_sizes) if work else None,
        "inference_scope": work.scope if work else None,
    }
