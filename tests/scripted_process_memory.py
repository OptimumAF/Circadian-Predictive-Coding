"""Keep genuinely scripted workflows independent of unrelated pytest imports."""

from src.shared.process_memory import ProcessRssSampler


def scripted_rss_sampler(*, interval_seconds: float) -> ProcessRssSampler:
    return ProcessRssSampler(
        interval_seconds=interval_seconds,
        read_rss_bytes=lambda: 128 * 1024**2,
    )
