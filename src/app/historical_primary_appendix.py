"""Locate the P6.11 report bytes inside an admitted P6.12a Markdown publication."""

from hashlib import sha256
import json
from typing import Any

from src.app.historical_findings import REPORT_ID

_HEADING = b"## Complete original report"
_NOTICE = (
    b"Pure reconstruction validates the entire stored declaration. It grants no fresh "
    b"official-reader, current-source or original execution authority. Report identity: "
)
_END = b"```\n"


def _report_start(raw: bytes) -> int:
    # The producer writes the report's original LF as the separator before the closing fence.
    # Search only the short prefix so a heading or backticks inside a JSON string stay inert.
    length = REPORT_ID["byte_count"]
    if type(length) is not int or length <= 0:
        raise ValueError("invalid historical report length")
    start = len(raw) - len(_END) - length
    identity = json.dumps(REPORT_ID, sort_keys=True).encode("ascii")
    marker = b"\n\n" + _HEADING + b"\n\n" + _NOTICE + identity + b".\n\n```json\n"
    if start <= len(marker) or not raw.endswith(_END) or not raw.endswith(marker, 0, start):
        raise ValueError("original report declaration or terminal fence differs")
    preface = raw[: start - len(marker)]
    if (
        preface.startswith(b"\xef\xbb\xbf")
        or b"\r" in preface
        or not preface.strip()
        or _HEADING in preface
        or b"```" in preface
    ):
        raise ValueError("ambiguous original report framing")
    preface.decode("utf-8", errors="strict")
    return start


def bind_appendix(raw: bytes, report: dict[str, Any]) -> dict[str, int | str]:
    """Return a zero-based UTF-8 span including the final LF and a one-based line."""
    if type(raw) is not bytes or type(report) is not dict:
        raise ValueError("expected saved Markdown bytes and a report object")
    start = _report_start(raw)
    stop = len(raw) - len(_END)
    with memoryview(raw)[start:stop] as body:
        digest = sha256(body).hexdigest()
        if digest != REPORT_ID["sha256"]:
            raise ValueError("historical report byte identity differs")
        # Match the historical JSON wire contract. This preserves numeric spellings
        # and distinguishes false from zero without invoking the study renderer.
        try:
            pretty = json.dumps(
                report, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False
            )
        except (TypeError, RecursionError, OverflowError) as exc:
            raise ValueError("invalid original report declaration") from exc
        if body != (pretty + "\n").encode("ascii"):
            raise ValueError("Markdown appendix differs from the paired findings")
    return {
        "offset": start,
        "length": stop - start,
        "sha256": digest,
        "line": raw.count(b"\n", 0, start) + 1,
    }
