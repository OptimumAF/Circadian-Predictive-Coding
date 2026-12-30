"""Deferred profile subprocess fixture. Keep pytest out of the three-second child."""

from hashlib import sha256
import json
from pathlib import Path
import sys
from types import CodeType, FunctionType, GetSetDescriptorType, ModuleType
from typing import NoReturn, cast

from provider_construction_profile import ProviderConstructionProfile
from provider_deferred_construction import DeferredConstructionRole
from provider_source_classes import FixtureSourceClasses, LoadedSourceClasses
from provider_source_loader import ApprovedSourceImport, FixtureSourceLoader

LABELS = (
    "module",
    "clock_class",
    "port_class",
    "factory",
    "clock_ctor",
    "clock_call",
    "port_ctor",
    "port_call",
    "delegate",
)
ZERO = dict.fromkeys(LABELS, 0)
SOURCE = b"""import deferredeffects
deferredeffects.counts['module'] += 1
deferredeffects.bodies.append('module')
class Clock:
    def __init__(self):
        deferredeffects.counts['clock_ctor'] += 1
        deferredeffects.bodies.append('clock_ctor')
        self.value = 7
        self.reads = 0
    def __call__(self):
        deferredeffects.counts['clock_call'] += 1
        deferredeffects.bodies.append('clock_call')
        self.reads += 1
        return self.value
deferredeffects.counts['clock_class'] += 1
deferredeffects.bodies.append('clock_class')
class Port:
    def __init__(self, value):
        deferredeffects.counts['port_ctor'] += 1
        deferredeffects.bodies.append('port_ctor')
        self.value = value
        self.calls = 0
    def __call__(self):
        deferredeffects.counts['port_call'] += 1
        deferredeffects.bodies.append('port_call')
        self.calls += 1
        return self.value()
deferredeffects.counts['port_class'] += 1
deferredeffects.bodies.append('port_class')
def factory():
    deferredeffects.counts['factory'] += 1
    deferredeffects.bodies.append('factory')
    clock = Clock()
    if deferredeffects.mode == 'capacityoverflow':
        Clock()
    early = clock()
    def delegate():
        deferredeffects.counts['delegate'] += 1
        deferredeffects.bodies.append('delegate')
        return 7
    port = Port(delegate)
    return clock, port, early, delegate
"""
MODULE_DICT = cast(
    GetSetDescriptorType, type.__dict__["__dict__"].__get__(ModuleType, type)["__dict__"]
)


class RecordingProfile(ProviderConstructionProfile):
    """Snapshot only; retain the original inherited abort and hard exit."""

    record_path: Path
    effects: dict

    def _abort(
        self, reason: str, label: str = "profile", attempt: int = 0, limit: int = 0
    ) -> NoReturn:
        try:
            raw = json.dumps(
                dict(
                    counts=self.counts,
                    side_effects=self.effects["counts"].copy(),
                    body_labels=list(self.effects["bodies"]),
                    enrollment_counts=list(self.enrollment_counts),
                )
            ).encode("utf8")
            if len(raw) <= 4096:
                self.record_path.write_bytes(raw)
        finally:
            super()._abort(reason, label, attempt, limit)


def make_parts(mode="positive", source: bytes = SOURCE):
    dependency = ModuleType("deferredeffects")
    effects = MODULE_DICT.__get__(dependency, ModuleType)
    effects.update(counts=ZERO.copy(), bodies=[], mode=mode)
    loader = FixtureSourceLoader((ApprovedSourceImport("deferredeffects", dependency),))
    classes = FixtureSourceClasses(loader)
    prepared = classes.prepare(
        source,
        sha256(source).hexdigest(),
        "bounded_deferred_source",
        "deferred.py",
        ("factory",),
        class_roots=("Clock", "Port"),
    )
    root_code = prepared.source.root_codes[0][1]
    delegate_index, delegate_code = next(
        (index, value) for index, value in enumerate(root_code.co_consts) if type(value) is CodeType
    )
    clock, port = prepared.classes
    roles = (
        DeferredConstructionRole(classes, prepared, 0, "factory", (), 1),
        DeferredConstructionRole(
            classes,
            prepared,
            1,
            "factory",
            (),
            1,
            "value",
            "value",
            "factory",
            (delegate_index,),
        ),
    )
    tokens = (
        prepared.source.module_code,
        clock.class_code,
        port.class_code,
        root_code,
        clock.constructor_code,
        clock.call_code,
        port.constructor_code,
        port.call_code,
        delegate_code,
    )
    limits = (1, 1, 1, 1, 2 if mode == "capacityoverflow" else 1, 2, 1, 1, 1)
    entries = tuple((code, label, limit) for code, label, limit in zip(tokens, LABELS, limits))
    return dict(
        dependency=dependency,
        effects=effects,
        classes=classes,
        prepared=prepared,
        roles=roles,
        entries=entries,
        events=[],
        root_code=root_code,
        delegate_index=delegate_index,
        delegate_code=delegate_code,
    )


def run_deferred_negative(mode, directory):
    path = Path(directory)
    parts = make_parts(mode)
    holders: list[LoadedSourceClasses] = []

    def prior(frame, event, arg):
        if event == "call" and frame.f_code is parts["root_code"]:
            holders[0].source.namespace["Clock"] = object()

    if mode == "priorhook-witness-swap":
        sys.setprofile(prior)
    guard = RecordingProfile(
        parts["entries"], path / "breach.json", (), deferred_roles=parts["roles"]
    )
    guard.record_path = path / "counts-sidecar.json"
    guard.effects = parts["effects"]
    try:
        with guard.measure():
            loaded = parts["classes"].execute(parts["prepared"])
            holders.append(loaded)
            root = loaded.source.roots[0]
            if mode == "unadmitted-constructor":
                loaded.classes[0].owner_type()
            elif mode == "unadmitted-provider":
                receiver = object.__new__(loaded.classes[0].owner_type)
                loaded.classes[0].raw_call(receiver)
            elif mode == "unadmitted-factory":
                root()
            else:
                guard.admit_source(loaded)
                if mode == "wrongglobals-caller":
                    foreign = FunctionType(root.__code__, root.__globals__.copy())
                    foreign()
                else:
                    root()
    except BaseException:
        (path / "caught").write_text("forbidden", encoding="utf8")
    (path / "continued").write_text("forbidden", encoding="utf8")


if __name__ == "__main__":
    run_deferred_negative(sys.argv[1], sys.argv[2])
