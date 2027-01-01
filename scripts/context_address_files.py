"""Physically admit the compact P6.11 report input and its two complete inspections."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re

from scripts.check_p63_saved_identities import VerificationError, _read_once
from src.app.historical_cost_input import DECLARATIONS, PIN

MEMBERS = (
    "p611-confirmation-costs.json",
    "p611-confirmation-costs-repeat.json",
    "p611-confirmation-report-cost-input.json",
)
_FIRST, _REPEAT, _COMPACT = MEMBERS
_Pin = tuple[int, str]

# Use the same original inspection identities as the compact cost projection.
# Only the fixed names above may be opened, regardless of any saved pointers.
PINS: dict[str, _Pin] = {
    entry["path"].removeprefix("artifacts/runs/"): (
        entry["identity"]["byte_count"],
        entry["identity"]["sha256"],
    )
    for entry in DECLARATIONS["complete_context_files"]
}
PINS[_COMPACT] = PIN


def _check_pins() -> None:
    if set(PINS) != set(MEMBERS) or PINS[_FIRST] != PINS[_REPEAT]:
        raise VerificationError("expected two matching inspections and one compact input")
    for name, pin in PINS.items():
        limit = 1_608_771 if name == _COMPACT else 112_635_395
        if (
            type(pin) is not tuple
            or len(pin) != 2
            or type(pin[0]) is not int
            or not 0 < pin[0] <= limit
            or type(pin[1]) is not str
            or re.fullmatch("[0-9a-f]{64}", pin[1]) is None
        ):
            raise VerificationError("invalid context input identity")


def _verify_file(
    path: Path,
    pin: _Pin,
    *,
    keep: bytearray | BytesIO | None = None,
    compare: bytearray | None = None,
) -> None:
    digest = sha256()
    offset = 0

    def consume(block: bytes) -> None:
        nonlocal offset
        end = offset + len(block)
        if not 0 < len(block) <= 64 * 1024 or end > pin[0]:
            raise VerificationError("invalid context input block")
        if compare is not None and not compare.startswith(block, offset):
            raise VerificationError("repeat inspection bytes differ")
        digest.update(block)
        if isinstance(keep, bytearray):
            keep[offset:end] = block
        elif keep is not None:
            keep.write(block)
        offset = end

    _read_once(path, (pin[0],), consume)
    if (offset, digest.hexdigest()) != pin:
        raise VerificationError("context file identity differs")


def verify(runs_dir: Path, *, retain: bool) -> tuple[bytearray, bytes]:
    """Bind three files once per pass, keeping just one full copy on admission."""
    _check_pins()
    if type(retain) is not bool:
        raise VerificationError("invalid retention flag")
    # Allocate the full body once. The repeat compares against it in place.
    # The completion pass needs only the two identical whole-file hash pins.
    full = bytearray(PINS[_FIRST][0] if retain else 0)
    compact = BytesIO()
    try:
        _verify_file(runs_dir / _FIRST, PINS[_FIRST], keep=full if retain else None)
        _verify_file(runs_dir / _REPEAT, PINS[_REPEAT], compare=full if retain else None)
        _verify_file(runs_dir / _COMPACT, PINS[_COMPACT], keep=compact if retain else None)
    except (OSError, ValueError):
        raise VerificationError("historical context source verification refused") from None
    return full, compact.getvalue()
