"""Deterministic inference clocks and partial batches, with no native model or data."""

from contextlib import nullcontext
from dataclasses import asdict, replace
import json
from types import SimpleNamespace

import pytest

from src.app import practical_backprop_benchmark as practical
from src.app import resnet50_benchmark as vision


@pytest.mark.parametrize("route", [vision, practical])
def test_unsupported_resolved_device_stops_before_seeding_or_loading(route, monkeypatch):
    class Unsupported:
        type = "mps"

        def __str__(self):
            return "mps:0"

    def forbidden(*args, **kwargs):
        pytest.fail("Unsupported timing backend reached benchmark preparation")

    runtime = SimpleNamespace(device=lambda request: Unsupported())
    monkeypatch.setattr(route, "require_torch", lambda: runtime)
    monkeypatch.setattr(route, "_set_seed", forbidden)
    monkeypatch.setattr(route, "_build_benchmark_loaders", forbidden)
    run = (
        vision.run_resnet50_benchmark
        if route is vision
        else practical.run_practical_backprop_benchmark
    )
    with pytest.raises(ValueError, match="timing requires a CPU or CUDA device"):
        run(vision.ResNet50BenchmarkConfig(device="mps:0"))


def test_checkpoint_preflight_keeps_its_own_earlier_device_boundary(monkeypatch):
    runtime = SimpleNamespace(device=lambda request: SimpleNamespace(type="mps"))
    monkeypatch.setattr(vision, "require_torch", lambda: runtime)
    with pytest.raises(ValueError, match="vision checkpoints require a CPU or CUDA device"):
        vision.run_resnet50_benchmark(
            vision.ResNet50BenchmarkConfig(device="mps"), checkpoint_store=SimpleNamespace()
        )


@pytest.mark.parametrize("variant", ["backprop", "predictive", "circadian"])
def test_validation_refuses_an_unsynchronized_candidate_before_fitting(variant, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unsupported candidate started training")

    monkeypatch.setattr(vision, f"_train_{variant}", forbidden)
    loaders = vision._TrainingLoaders(object(), object(), object(), 2)
    with pytest.raises(ValueError, match="timing requires a CPU or CUDA device"):
        vision.benchmark_validation_candidate(
            variant, None, "xpu:1", loaders, vision.ResNet50BenchmarkConfig()
        )


@pytest.mark.parametrize("device", ["mps", "xpu:0", "meta", "cuda_alias:0", "auto"])
def test_direct_inference_rejects_unverified_backends_before_loading(device):
    class SealedLoader:
        def __iter__(self):
            pytest.fail("Timing opened a loader before checking synchronization support")

    with pytest.raises(ValueError, match="timing requires a CPU or CUDA device"):
        vision._benchmark_inference(None, device, SealedLoader(), lambda _: None, 1, 1)


@pytest.mark.parametrize("variant", ["backprop", "predictive", "circadian"])
def test_compatibility_routes_refuse_unsupported_device_before_requesting_data(variant):
    run = getattr(vision, f"_benchmark_{variant}")
    with pytest.raises(ValueError, match="timing requires a CPU or CUDA device"):
        run(None, "mps", None, vision.ResNet50BenchmarkConfig())


@pytest.mark.parametrize(
    "requested,available,resolved",
    [
        ("auto", False, "cpu"),
        ("auto", True, "cuda"),
        ("cpu", True, "cpu"),
        ("cpu:0", False, "cpu:0"),
        ("cuda", True, "cuda"),
        ("cuda:2", True, "cuda:2"),
    ],
)
def test_timed_device_resolution_retains_cpu_and_cuda_choices(requested, available, resolved):
    runtime = SimpleNamespace(device=str, cuda=SimpleNamespace(is_available=lambda: available))
    device = vision._resolve_device(runtime, requested)
    assert device == resolved
    vision._require_inference_timing_device(device)


@pytest.mark.parametrize("validation", [False, True])
@pytest.mark.parametrize("backprop", [False, True])
def test_reports_synchronized_batch_latency_and_actual_sample_visits(
    monkeypatch, validation, backprop
):
    events: list[str | tuple[str, int]] = []
    ticks = iter((1.0, 1.001, 2.0, 2.003, 3.0, 3.005, 4.0, 4.011))

    def clock():
        events.append("clock")
        return next(ticks)

    def sync(*, device):
        assert device == "cuda:1"
        events.append("sync")

    class Images:
        def __init__(self, size):
            self.shape = (size, 3, 2, 2)

        def to(self, device):
            assert device == "cuda:1"
            events.append(("transfer", self.shape[0]))
            return self

    def forward(images):
        events.append(("forward", images.shape[0]))

    runtime = SimpleNamespace(no_grad=nullcontext, cuda=SimpleNamespace(synchronize=sync))
    model = SimpleNamespace(parameter_count=lambda: 17, trainable_parameter_count=lambda: 10)
    setattr(model, "forward_logits" if backprop else "predict_logits", forward)
    loader = [(Images(n), None) for n in (8, 3)]
    outcome = vision._TrainingOutcome(
        model_name="BackpropResNet50" if backprop else "PredictiveCodingResNet50",
        model=model,
        epochs_ran=1,
        validation_accuracy=0.25,
        train_seconds=2.0,
        seen_samples=11,
        step_times_ms=(1.0,),
        uses_backprop_metric=backprop,
    )
    cfg = vision.ResNet50BenchmarkConfig(batch_size=8, warmup_batches=1, inference_batches=4)

    def score(torch, source, batches, device, max_batches):
        assert torch is runtime and source is model and batches is loader
        assert device == "cuda:1" and max_batches is None
        return 0.5, 0.75

    monkeypatch.setattr(vision, "perf_counter", clock)
    monkeypatch.setattr(
        vision, "_compute_backprop_metrics" if backprop else "_compute_pc_metrics", score
    )
    finalize = vision._finalize_validation_report if validation else vision._finalize_test_report
    report = finalize(runtime, "cuda:1", outcome, loader, cfg)
    expected = [("transfer", 8), ("forward", 8), "sync"]
    for n in (3, 8, 3, 8):
        expected.extend([("transfer", n), "sync", "clock", ("forward", n), "sync", "clock"])
    assert events == expected
    assert report.inference_seconds == pytest.approx(0.020)
    assert report.inference_samples_per_second == pytest.approx(22 / 0.020)
    assert report.inference_latency_mean_ms == pytest.approx(5)
    assert report.inference_latency_p50_ms == pytest.approx(4)
    assert report.inference_latency_p95_ms == pytest.approx(10.1)
    assert report.inference_work == vision.InferenceWork(2, 1, 4, 22, (3, 8, 3, 8))
    payload = json.loads(json.dumps(asdict(report), allow_nan=False))
    assert payload["inference_work"]["batch_sizes"] == [3, 8, 3, 8]
    assert (
        payload["inference_work"]["scope"]
        == "synchronized forward after transfer, excluding warmup"
    )
    assert ("test_accuracy" in payload) is not validation
    if backprop and not validation:
        assert isinstance(report, vision.ModelSpeedReport)
        result = vision.ResNet50BenchmarkResult("cuda:1", cfg, [report], {})
        text = vision.format_resnet50_benchmark_result(result)
        assert "22 samples in 4 batches" in text and "p50=4.00 ms per batch" in text
        older = replace(
            report, inference_work=None, inference_seconds=None, inference_latency_p50_ms=None
        )
        assert "p50=" not in vision.format_resnet50_benchmark_result(
            replace(result, reports=[older])
        )


def test_no_partial_or_empty_timing_report_on_failure():
    with pytest.raises(ValueError, match="empty"):
        vision._benchmark_inference(None, "cpu", [], lambda x: x, 0, 1)
    with pytest.raises(ValueError, match="positive"):
        vision._benchmark_inference(None, "cpu", [], lambda x: x, 0, 0)

    calls = []

    def interrupted(batch):
        calls.append(batch)
        if len(calls) == 2:
            raise RuntimeError("cut short")

    images = SimpleNamespace(to=lambda device: SimpleNamespace(shape=(2,)))
    with pytest.raises(RuntimeError, match="cut short"):
        vision._benchmark_inference(
            SimpleNamespace(no_grad=nullcontext), "cpu", [(images, None)], interrupted, 0, 5
        )
    assert len(calls) == 2
