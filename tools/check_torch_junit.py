"""Require passing pytest JUnit cases from every file selected by the CPU job."""

from collections.abc import Mapping
import os
from pathlib import Path
import re
import xml.etree.ElementTree as ET


def required_reports(env: Mapping[str, str]) -> dict[str, set[str]]:
    """Bind each file to exactly one report, including the isolated recurrent runs."""
    reports: dict[str, set[str]] = {}
    selected: set[str] = set()
    for variable, report in (
        ("TORCH_CPU_TESTS", "torch-cpu.xml"),
        ("TORCH_REFERENCES", "torch-references.xml"),
        ("TORCH_TICKETS", "torch-tickets.xml"),
        ("RECURRENT_TESTS", None),
    ):
        paths = env.get(variable, "").split()
        if not paths or (variable == "TORCH_TICKETS" and len(paths) != 1):
            raise ValueError(f"Invalid selection for {variable}")
        for path in paths:
            if not re.fullmatch(r"tests/test_[a-z0-9_]+\.py", path) or path in selected:
                raise ValueError(f"Invalid or duplicate test path in {variable}: {path}")
            selected.add(path)
            filename = report or Path(path).with_suffix(".xml").name
            reports.setdefault(filename, set()).add(path)
    return reports


def check_report(path: Path, expected: set[str]) -> None:
    """Check one pytest invocation using its default xunit2 module identities."""
    root = ET.parse(path).getroot()
    if root.tag != "testsuites" or len(root) != 1 or root[0].tag != "testsuite":
        raise ValueError(f"{path}: expected one pytest suite")
    suite = root[0]
    cases = suite.findall("testcase")
    if suite.find(".//testsuite") is not None or cases != list(suite.iter("testcase")):
        raise ValueError(f"{path}: unexpected nested pytest results")
    # Pytest can count successful subtests separately while emitting a single
    # testcase for their parent. Only actual testcase rows prove file presence.
    count = suite.get("tests", "")
    if not cases or not re.fullmatch(r"[1-9][0-9]*", count) or int(count) < len(cases):
        raise ValueError(f"{path}: inconsistent or empty pytest case count")
    for counter, outcome in (("skipped", "skipped"), ("failures", "failure"), ("errors", "error")):
        if suite.get(counter) != "0" or suite.find(f".//{outcome}") is not None:
            raise ValueError(f"{path}: expected zero {counter} and complete reporting")

    observed = set()
    for case in cases:
        # Class collectors follow the dotted module. Parameter and subtest
        # descriptions belong to the case name and may themselves contain dots.
        parts = case.get("classname", "").split(".")
        if (
            len(parts) < 2
            or parts[0] != "tests"
            or not all(part.isidentifier() for part in parts[1:])
            or not case.get("name", "").strip()
        ):
            raise ValueError(f"{path}: missing or invalid pytest case identity")
        observed.add(f"tests/{parts[1]}.py")
    if observed != expected:
        raise ValueError(
            f"{path}: missing modules {sorted(expected - observed)}, "
            f"unexpected modules {sorted(observed - expected)}"
        )


def check_coverage(directory: Path, env: Mapping[str, str]) -> None:
    for filename, expected in required_reports(env).items():
        check_report(directory / filename, expected)


if __name__ == "__main__":
    try:
        check_coverage(Path.cwd(), os.environ)
    except (ValueError, OSError, ET.ParseError) as error:
        raise SystemExit(f"Torch CPU coverage: {error}") from error
