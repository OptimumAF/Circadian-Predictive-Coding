"""Export the accepted historical P6.12 development ledger to a new directory.

The original and repeat must both match before projection. Keep the input and
output trees isolated and quiescent. Preserve partial exports after any refusal.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from hashlib import sha256
import importlib.metadata
from io import BytesIO
import json
import math
import os
from pathlib import Path
import stat
import sys
from typing import Any

from scripts.check_p63_saved_identities import _fingerprint, _inspect, _read_once, _reject_link
from scripts.development_ledger_pages import draw_pages
from src.app.historical_development_ledger import build_view

# Both original file identities are frozen in src/config/p612_findings_inputs.json.
_ACCEPTED = (43_831_409, "1e58fc0d835af4b01558524eb6fcdf6c713a5ed830fbbcedef3bda8937172f87")
_FILENAMES = (
    "p612-development-findings.result.json",
    "p612-development-findings-repeat.result.json",
)
PINS = dict.fromkeys(_FILENAMES, _ACCEPTED)
OUTPUT_LIMIT = 32 * 1024 * 1024
_PAGE_COUNT = 12


def _directory(path: Path) -> os.stat_result:
    if os.name == "nt" and path.drive.casefold() != "d:":
        raise ValueError("use a physical D: directory")
    _, info = _inspect(path)
    _reject_link(info)
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError("expected a physical directory")
    return info


def _check_destination(runs_dir: Path, output_dir: Path) -> None:
    _directory(runs_dir)
    _directory(output_dir.parent)
    if (
        not output_dir.name
        or output_dir.name == ".."
        or len(str(output_dir / "manifest.json")) > 4096
        or output_dir.is_reserved()
        or ":" in output_dir.name
        or output_dir.name.endswith((" ", "."))
    ):
        raise ValueError("invalid export directory name")
    root = runs_dir.resolve(strict=True)
    target = output_dir.parent.resolve(strict=True) / output_dir.name
    if target.is_relative_to(root) or root.is_relative_to(target):
        raise ValueError("source and export directory must be disjoint")
    try:
        output_dir.lstat()
    except FileNotFoundError:
        return
    raise FileExistsError("expected an unoccupied export directory")


def _pins(runs_dir: Path, *, retain: bool) -> bytearray:
    if tuple(PINS) != _FILENAMES or len(set(PINS.values())) != 1:
        raise ValueError("expected the two matching development pins")
    body = bytearray()
    for name, (count, expected) in PINS.items():
        if type(count) is not int or not 0 < count <= _ACCEPTED[0]:
            raise ValueError("invalid historical ledger size")
        digest = sha256()

        def consume(chunk: bytes) -> None:
            digest.update(chunk)
            # Keep just the original until its repeat passes, then decode once.
            if retain and name == _FILENAMES[0]:
                body.extend(chunk)

        _read_once(runs_dir / name, (count,), consume)
        if digest.hexdigest() != expected:
            raise ValueError("historical ledger differs from the accepted SHA-256")
    return body


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("duplicate key in the historical ledger")
    return row


def _finite(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("non-finite number in the historical ledger")
    return value


def _decode(raw: bytearray) -> dict[str, Any]:
    text = raw.decode("utf-8")
    raw.clear()
    ledger = json.loads(
        text, object_pairs_hook=_unique, parse_float=_finite, parse_constant=_finite
    )
    if not isinstance(ledger, dict):
        raise ValueError("expected one development ledger object")
    return ledger


def _json(record: dict[str, Any]) -> bytes:
    text = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return (text + "\n").encode("utf-8")


def _version() -> str:
    return importlib.metadata.version("reportlab")


def _graphics() -> tuple[Any, Any, Any]:
    from reportlab.graphics import renderPDF, renderSVG
    from reportlab.pdfgen.canvas import Canvas

    return Canvas, renderPDF, renderSVG


def _encode_pages(
    pages: Iterable[Any], *, page_count: int = _PAGE_COUNT, limit: int | None = None
) -> tuple[bytes, list[bytes]]:
    """Use one drawing at a time for the matching PDF page and numbered SVG."""
    if limit is None:
        limit = OUTPUT_LIMIT
    canvas_type, render_pdf, render_svg = _graphics()
    pdf = BytesIO()
    canvas = None
    svgs: list[bytes] = []
    svg_size = 0
    for page in pages:
        if len(svgs) >= page_count:
            raise ValueError("extra historical page")
        size = (page.width, page.height)
        if canvas is None:
            canvas = canvas_type(pdf, pagesize=size, invariant=1)
        canvas.setPageSize(size)
        render_pdf.draw(page, canvas, 0, 0)
        canvas.showPage()
        image = render_svg.drawToString(page)
        if isinstance(image, str):
            image = image.encode("utf-8")
        if type(image) is not bytes or not image:
            raise ValueError("expected a nonempty SVG")
        svg_size += len(image)
        if svg_size > limit:
            raise ValueError("SVG pages exceed export limit")
        svgs.append(image)
    if canvas is None or len(svgs) != page_count:
        raise ValueError(f"expected {page_count} historical pages")
    canvas.save()
    return pdf.getvalue(), svgs


def _identity(body: bytes) -> dict[str, object]:
    return {"bytes": len(body), "sha256": sha256(body).hexdigest()}


def _write(path: Path, data: bytes) -> None:
    with path.open("xb") as stream:
        if stream.write(data) != len(data):
            raise OSError("incomplete historical write")
        stream.flush()
        opened = os.fstat(stream.fileno())
    _, saved = _inspect(path)
    _fingerprint(saved)
    if saved.st_size != len(data) or not os.path.samestat(opened, saved):
        raise ValueError("export file identity changed")


def export(runs_dir: Path, output_dir: Path) -> None:
    """Project once and write a completion manifest only after the late input check."""
    _check_destination(runs_dir, output_dir)
    view = build_view(_decode(_pins(runs_dir, retain=True)))
    numbers = _json(view)
    if len(numbers) > OUTPUT_LIMIT:
        raise ValueError("numerical ledger exceeds export limit")

    # Graphics are optional, and a bad or unpinned input must never reach the renderer.
    version = _version()
    pdf, svgs = _encode_pages(draw_pages(view))
    if len(svgs) != _PAGE_COUNT:
        raise ValueError("expected twelve SVG outputs")
    files = {"ledger.json": numbers, "ledger.pdf": pdf}
    for number, data in enumerate(svgs, 1):
        files[f"{number:02d}.svg"] = data
    if any(type(data) is not bytes or not data for data in files.values()):
        raise ValueError("empty or invalid historical output")
    manifest = _json(
        {
            "schema": "p612-development-ledger-export-v1",
            "inputs": {
                name: {"bytes": count, "sha256": digest} for name, (count, digest) in PINS.items()
            },
            "outputs": {name: _identity(data) for name, data in files.items()},
            "page_count": _PAGE_COUNT,
            "python": sys.version.split()[0],
            "reportlab": version,
        }
    )
    if sum(map(len, files.values())) + len(manifest) > OUTPUT_LIMIT:
        raise ValueError("historical export exceeds total byte limit")

    _check_destination(runs_dir, output_dir)
    output_dir.mkdir()
    folder = _directory(output_dir)
    for name, data in files.items():
        if not os.path.samestat(folder, _directory(output_dir)):
            raise ValueError("destination changed during export")
        _write(output_dir / name, data)
    _pins(runs_dir, retain=False)
    if not os.path.samestat(folder, _directory(output_dir)):
        raise ValueError("destination changed before manifest")
    _write(output_dir / "manifest.json", manifest)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        export(args.runs_dir, args.output_dir)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(2, f"development ledger export refused: {type(error).__name__}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
