"""Export the six pinned historical P6.3 sleep records to one new local directory.

Use isolated source and destination trees. Preserve partial files on refusal.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
import stat
import sys
from typing import Any

from scripts.p63_sleep_page import draw_page
from src.app.historical_sleep_preflight import PINS, build_view


OUTPUT_LIMIT = 8 * 1024 * 1024
_INPUT_LIMIT = 105_888
_PATH_LIMIT = 4096


def _check_path(path: Path) -> None:
    if (
        not path.is_absolute()
        or ".." in path.parts
        or len(str(path)) > _PATH_LIMIT
        or path.is_reserved()
        or path.drive.startswith("\\\\")
        or any(":" in part or part.endswith((" ", ".")) for part in path.parts[1:])
    ):
        raise ValueError("expected a bounded absolute local path without traversal or aliases")


def _physical(path: Path) -> os.stat_result:
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValueError("linked paths and reparse points are not allowed")
    return info


def _directory(path: Path) -> os.stat_result:
    _check_path(path)
    for parent in reversed(path.parents):
        if not stat.S_ISDIR(_physical(parent).st_mode):
            raise ValueError("expected a physical parent directory")
    info = _physical(path)
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError("expected a physical directory")
    return info


def _check_destination(source: Path, destination: Path) -> None:
    _directory(source)
    _check_path(destination)
    _check_path(destination / "manifest.json")
    _directory(destination.parent)
    # Resolve existing directories only after rejecting linked path components.
    root = source.resolve(strict=True)
    target = destination.parent.resolve(strict=True) / destination.name
    if target.is_relative_to(root) or root.is_relative_to(target):
        raise ValueError("historical inputs and export directory must be disjoint")
    try:
        destination.lstat()
    except FileNotFoundError:
        return
    raise FileExistsError("export requires a new destination")


def _regular(path: Path, size: int) -> os.stat_result:
    _check_path(path)
    _directory(path.parent)
    info = _physical(path)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != size:
        raise ValueError("expected a single-link regular file of the registered size")
    return info


def _read_inputs(
    root: Path, pins: dict[str, tuple[int, str]], input_limit: int
) -> dict[str, bytes]:
    if len(pins) != 6 or sum(size for size, _ in pins.values()) > input_limit:
        raise ValueError("invalid six-file historical register")
    checked = {}
    for name, (size, _) in pins.items():
        relative = Path(name)
        if (
            relative.anchor
            or ".." in relative.parts
            or relative.as_posix() != name
            or "\\" in name
            or size <= 0
        ):
            raise ValueError("invalid relative historical input pin")
        checked[name] = _regular(root / name, size)

    bodies = {}
    for name, (size, digest) in pins.items():
        path = root / name
        with path.open("rb") as stream:
            if not os.path.samestat(checked[name], os.fstat(stream.fileno())):
                raise ValueError("historical file changed before reading")
            raw = stream.read(size + 1)
        if (
            len(raw) != size
            or sha256(raw).hexdigest() != digest
            or not os.path.samestat(checked[name], _regular(path, size))
        ):
            raise ValueError("historical file differs from its whole-file pin")
        bodies[name] = raw
    return bodies


def _json(record: dict[str, Any]) -> bytes:
    return (json.dumps(record, indent=2, allow_nan=False, ensure_ascii=False) + "\n").encode()


def _identity(body: bytes) -> dict[str, object]:
    return {"bytes": len(body), "sha256": sha256(body).hexdigest()}


def _export(
    runs_dir: Path,
    output_dir: Path,
    *,
    pins: dict[str, tuple[int, str]],
    input_limit: int,
    output_limit: int,
    project: Callable[[dict[str, bytes]], dict[str, Any]],
    draw: Callable[[dict[str, Any]], Any],
    schema: str,
) -> None:
    """Project once, publish exclusively, then verify both complete input triples again."""
    _check_destination(runs_dir, output_dir)
    originals = _read_inputs(runs_dir, pins, input_limit)
    view = project(originals.copy())
    numbers = _json(view)

    # Delay the optional package until the entire source and view have passed.
    from reportlab.graphics import renderPDF, renderSVG

    drawing = draw(view)
    pdf = renderPDF.drawToString(drawing, invariant=1)
    svg = renderSVG.drawToString(drawing)
    outputs = {
        "sleep.json": numbers,
        "sleep.pdf": pdf,
        "sleep.svg": svg.encode("utf-8") if isinstance(svg, str) else svg,
    }
    if any(type(data) is not bytes or not data for data in outputs.values()):
        raise ValueError("renderer must return nonempty documents")
    manifest = {
        "schema": schema,
        "inputs": {name: _identity(data) for name, data in originals.items()},
        "outputs": {name: _identity(data) for name, data in outputs.items()},
        "python": sys.version.split()[0],
        "reportlab": importlib.metadata.version("reportlab"),
    }
    outputs["manifest.json"] = _json(manifest)
    if sum(map(len, outputs.values())) > output_limit:
        raise ValueError("historical export exceeds total byte limit")

    # Reserve the leaf only after both encoders succeed. Never retry a partial write.
    _check_destination(runs_dir, output_dir)
    output_dir.mkdir()
    folder = _directory(output_dir)
    for name, data in outputs.items():
        if not os.path.samestat(folder, _directory(output_dir)):
            raise ValueError("output directory changed during export")
        path = output_dir / name
        _check_path(path)
        with path.open("xb") as stream:
            if stream.write(data) != len(data):
                raise OSError("incomplete write during historical export")
        _regular(path, len(data))
    if _read_inputs(runs_dir, pins, input_limit) != originals:
        raise ValueError("historical sources changed during export")


def _main(exporter: Callable[[Path, Path], None], description: str | None) -> int:
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        exporter(args.runs_dir, args.output_dir)
    except (OSError, ValueError, ImportError, importlib.metadata.PackageNotFoundError) as error:
        parser.exit(2, f"historical sleep export refused: {type(error).__name__}: {error}\n")
    return 0


def export(runs_dir: Path, output_dir: Path) -> None:
    """Export the training-only triples under the original preflight limits."""
    _export(
        runs_dir,
        output_dir,
        pins=PINS,
        input_limit=_INPUT_LIMIT,
        output_limit=OUTPUT_LIMIT,
        project=build_view,
        draw=draw_page,
        schema="p63-sleep-preflight-export-v1",
    )


def main() -> int:
    return _main(export, __doc__)


if __name__ == "__main__":
    raise SystemExit(main())
