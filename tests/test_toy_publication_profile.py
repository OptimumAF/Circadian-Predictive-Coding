"""Exercise the real CLI and both JSON adapters over invented reports and memory ports."""

from dataclasses import dataclass
from io import StringIO
import json
import sys
from types import SimpleNamespace

import pytest

from src.adapters import cli
from src.config.settings import Settings
from src.infra import local_result_json
from src.infra.local_result_timing import ResultWriteTiming


@dataclass(frozen=True)
class Report:
    answer: float


def interval(stage, duration, raised=False):
    return {"stage": stage, "elapsed_ns": duration, "raised": raised}


def expected_write(destination, fault):
    # Ticks advance one unit per read. A parent's interval includes nested stages.
    result = destination == "result"
    failed = (result and fault in ("open", "nonfinite")) or (not result and fault == "close")
    stages = [interval("convert", 1)] if result else []
    missing = result and fault == "bad-tick"
    stages.append(interval("encode", None if missing else 1, fault == "nonfinite"))
    if fault != "nonfinite":
        stages.append(interval("file", 1, failed))
    return {
        "destination": destination,
        "writer": interval("writer", 2 * len(stages) + 1, failed),
        "stages": stages,
    }


class Destination:
    def __init__(self, key, ports):
        self.key = key
        self.ports = ports

    def exists(self):
        return self.ports.fault == "occupied" and self.key == "config"

    def resolve(self):
        return self.key

    def open(self, mode, *, encoding):
        assert mode == "x" and encoding == "utf-8"
        assert self.key not in self.ports.opened
        self.ports.opened.append(self.key)
        if self.ports.fault == "open" and self.key == "result":
            raise self.ports.refused
        return self

    def __enter__(self):
        return self

    def write(self, content):
        assert self.key not in self.ports.documents
        self.ports.documents[self.key] = content
        return len(content)

    def __exit__(self, kind, error, traceback):
        self.ports.events.append(f"close:{self.key}")
        if self.ports.fault == "close" and self.key == "config":
            raise self.ports.close_error


class Ports:
    def __init__(self, fault, reads):
        self.fault = fault
        self.read_limit = reads
        self.reads = 0
        self.events: list[str] = []
        self.opened: list[str] = []
        self.documents: dict[str, str] = {}
        self.refused = FileExistsError("in-memory exclusive refusal")
        self.close_error = OSError("synthetic close failure")
        self.report = Report(float("nan") if fault == "nonfinite" else 0.25)
        self.resolved = {"setting": "invented"}
        self.profile = SimpleNamespace(snapshot=self.snapshot)

    def path(self, path):
        if type(path) is Destination:
            return path
        assert path in ("result", "config")
        return Destination(path, self)

    def snapshot(self):
        assert "snapshot" not in self.events
        self.events.append("snapshot")
        return {"experiment": {"elapsed_ns": 97}, "calls": []}

    def run(self, *, config, **options):
        assert not self.events
        expected = {} if self.fault == "ordinary" else {"component_profile": self.profile}
        assert options == expected
        self.events.append("run")
        return self.report

    def collector(self):
        assert "run" in self.events and "collector" not in self.events
        assert self.read_limit and not self.opened
        self.events.append("collector")
        return ResultWriteTiming(self.stamp)

    def stamp(self):
        if self.reads >= self.read_limit:
            pytest.fail("undeclared writer boundary")
        self.reads += 1
        if self.fault == "bad-tick" and self.reads == 4:
            raise OSError("scripted unavailable result encode boundary")
        return self.reads

    def summary(self, report):
        assert report is self.report
        self.events.append("summary")
        return "literal summary"


class ProfileStream(StringIO):
    def __init__(self, ports):
        super().__init__()
        self.ports = ports

    def write(self, message):
        if message.strip():
            assert "stderr" not in self.ports.events
            self.ports.events.append("stderr")
        written = super().write(message)
        if self.ports.fault == "close":
            raise BrokenPipeError("diagnostic channel failed too")
        return written


@pytest.mark.parametrize(
    "requested,fault,reads",
    [
        ("both", "ordinary", 0),
        ("none", "ok", 0),
        ("result", "ok", 8),
        ("config", "ok", 6),
        ("both", "bad-tick", 14),
        ("both", "open", 8),
        ("both", "close", 14),
        ("result", "nonfinite", 6),
        ("both", "occupied", 0),
    ],
)
def test_cli_reports_only_attempted_publications(monkeypatch, requested, fault, reads):
    ports = Ports(fault, reads)
    stdout, stderr = StringIO(), ProfileStream(ports)
    names = [name for name in ("result", "config") if requested in (name, "both")]
    args = ["toy"]
    if fault != "ordinary":
        args.append("--profile-components")
    if "config" in names:
        args.extend(["--resolved-config", "config"])
    if "result" in names:
        args.extend(["--json-result", "result"])

    with monkeypatch.context() as patch:
        patch.setattr(sys, "argv", args)
        patch.setattr(sys, "stderr", stderr)
        patch.setattr(sys, "stdout", stdout)
        patch.setattr(cli, "load_settings_from_env", Settings)
        patch.setattr(cli, "build_resolved_toy_record", lambda *args: ports.resolved)
        patch.setattr(cli, "ToyComponentProfile", lambda: ports.profile)
        patch.setattr(cli, "run_experiment", ports.run)
        patch.setattr(cli, "format_experiment_result", ports.summary)
        patch.setattr(cli, "ResultWriteTiming", ports.collector)
        patch.setattr(cli, "Path", ports.path)
        patch.setattr(local_result_json, "Path", ports.path)
        if fault == "occupied":
            with pytest.raises(FileExistsError):
                cli.main()
            assert not ports.events and not ports.reads and not ports.opened
            assert not ports.documents and not stdout.getvalue() and not stderr.getvalue()
            return
        if fault in ("open", "close"):
            with pytest.raises(OSError) as caught:
                cli.main()
            assert caught.value is (ports.refused if fault == "open" else ports.close_error)
        elif fault == "nonfinite":
            with pytest.raises(ValueError):
                cli.main()
        else:
            cli.main()

    attempted = ["result"] if fault == "open" else names
    assert ports.reads == reads
    assert ports.events.count("collector") == int(reads > 0)
    assert ports.opened == ([] if fault == "nonfinite" else attempted)
    written = [] if fault in ("open", "nonfinite") else names
    assert list(ports.documents) == written
    assert ports.resolved == {"setting": "invented"}
    for key in written:
        expected = (
            ports.resolved
            if key == "config"
            else {"answer": 0.25, "resolved_config": ports.resolved}
        )
        assert ports.documents[key] == json.dumps(expected, indent=2) + "\n"
    success = fault not in ("open", "close", "nonfinite")
    assert stdout.getvalue() == ("literal summary\n" if success else "")
    expected_events = ["run", *(f"close:{key}" for key in written)]
    if fault != "ordinary":
        assert ports.events.count("snapshot") == 1
        expected_events.append("stderr")
        profile = {"experiment": {"elapsed_ns": 97}, "calls": []}
        if attempted:
            profile["artifact_writes"] = [expected_write(name, fault) for name in attempted]
        assert json.loads(stderr.getvalue()) == profile
    else:
        assert not stderr.getvalue()
    if success:
        expected_events.append("summary")
    assert [e for e in ports.events if e not in ("snapshot", "collector")] == expected_events
