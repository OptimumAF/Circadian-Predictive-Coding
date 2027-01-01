"""Resolve stored development settings and roles without opening any study source."""

from hashlib import sha256
import json
import re
from typing import Any

from src.app.historical_development_ledger import build_view
from src.app.historical_development_pointers import bind_cells

_Row = dict[str, Any]
_COUNTS = {
    "a_train": 72,
    "a_inner_guard": 24,
    "a_outer_selection": 24,
    "b_train": 36,
    "b_inner_guard": 12,
    "b_outer_selection": 12,
}
_PILOTS = ("gating", "replay")


def _encoded(value: Any) -> str:
    # Match the original manifest wire format, distinguishing 1, 1.0 and true.
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value: Any) -> str:
    return sha256(_encoded(value).encode("utf-8")).hexdigest()


def _check_scope(scope: _Row) -> None:
    manifest = scope["manifest"]
    if (
        scope["schema_id"] != "p67_confirmation_scope_inspection_v1"
        or scope["protocol_id"] != "continual_mechanism_confirmation_scope_v1"
        or scope["confirmation_source_constructed"] is not False
        or scope["confirmation_scored"] is not False
        or scope["final_released"] is not False
        or scope["manifest_sha256"] != _digest(manifest)
        or _encoded(manifest["role_counts"]) != _encoded(list(_COUNTS.values()))
        or len(scope["development_references"]) != 6
    ):
        raise ValueError("development scope declaration differs")


def _check_setting(request: _Row, family: _Row, train: _Row) -> None:
    settings = request["manifest"]
    encoded = _encoded(settings)
    arms = [arm["name"] if isinstance(arm, dict) else arm for arm in settings["arms"]]
    if (
        type(settings["arms"]) is not list
        or encoded != family["development_manifest_json"]
        or encoded != _encoded(train["manifest"])
        or request["manifest_sha256"] != family["development_manifest_sha256"]
        or request["manifest_sha256"] != sha256(encoded.encode("utf-8")).hexdigest()
        or _encoded(settings["seeds"]) != _encoded(family["development_seeds"])
        or arms != family["arms"]
    ):
        raise ValueError("development setting differs")


def _answer(bundle: _Row, reference: _Row, family: _Row) -> _Row:
    request, result = bundle["parts"]["request"], bundle["parts"]["result"]
    files = bundle["files"]
    sources = request["source_sha256"]
    # The saved scope used the producer's native path separator.
    if (
        bundle["family"] != family["name"]
        or reference["directory"].replace("\\", "/") != bundle["directory"]
        or reference["file_sha256"] != {key: value["sha256"] for key, value in files.items()}
        or files["result"]["sha256"] != family["development_result_sha256"]
        or type(reference["result_bytes"]) is not int
        or reference["result_bytes"] != files["result"]["byte_count"]
        or type(sources) is not dict
        or not sources
        or any(not re.fullmatch("[0-9a-f]{64}", digest) for digest in sources.values())
        or sources != reference["source_sha256"]
        or _digest(sources) != family["development_source_map_sha256"]
        or result["final_released"] is not False
    ):
        raise ValueError("development bundle and scope reference differ")
    pilot = family["name"] in _PILOTS
    if not pilot and result["outer_selection_scored"] is not True:
        raise ValueError("missing saved development selection seal")
    train = result if pilot else result["train_facts"]
    _check_setting(request, family, train)
    return result


def _roles(result: _Row, pilot: bool, seeds: list[int]) -> list[_Row]:
    train = result if pilot else result["train_facts"]
    prefix = "source_role" if pilot else "role"
    saved = train["seed_results"]
    if type(saved) is not list or len(saved) != len(seeds):
        raise ValueError("incomplete development role declaration")
    roles = []
    for row, seed in zip(saved, seeds, strict=True):
        counts = row[f"{prefix}_counts"]
        hashes = row[f"{prefix}_hashes"]
        if (
            type(row["seed"]) is not int
            or row["seed"] != seed
            or _encoded(counts) != _encoded(_COUNTS)
            or hashes.keys() != _COUNTS.keys()
            or any(not re.fullmatch("[0-9a-f]{64}", digest) for digest in hashes.values())
            or len(set(hashes.values())) != len(_COUNTS)
        ):
            raise ValueError("development seed, role count or identity differs")
        roles.append(hashes)
    return roles


def _addresses(group: int, family: _Row, original: _Row, repeat: _Row) -> list[_Row]:
    pilot = family["name"] in _PILOTS
    root = "/seed_results" if pilot else "/train_facts/seed_results"
    prefix = "source_role" if pilot else "role"
    setting = f"/original_inputs/original_scope/manifest/families/{group}/development_manifest_json"
    return [
        {
            "seed": seed,
            "arms": family["arms"],
            "original_bundle": 2 * group,
            "repeat_bundle": 2 * group + 1,
            "setting_pointer": setting,
            "role_counts_pointer": f"{root}/{index}/{prefix}_counts",
            "role_hashes_pointer": f"{root}/{index}/{prefix}_hashes",
            "original_result": original,
            "repeat_result": repeat,
        }
        for index, seed in enumerate(family["development_seeds"])
    ]


def _bindings(inputs: _Row) -> dict[str, list[_Row]]:
    scope = inputs["original_scope"]
    _check_scope(scope)
    bundles = inputs["development_bundles"]
    families = scope["manifest"]["families"]
    bindings = {}
    shared: dict[int, _Row] = {}
    for group, family in enumerate(families):
        name = family["name"]
        reference = scope["development_references"][group]
        if reference["family"] != name or len(reference["bundles"]) != 2:
            raise ValueError("development scope reference order differs")
        original, repeat = (
            _answer(bundles[2 * group + offset], attempt, family)
            for offset, attempt in enumerate(reference["bundles"])
        )
        seeds = family["development_seeds"]
        pilot = name in _PILOTS
        roles = _roles(original, pilot, seeds)
        if roles != _roles(repeat, pilot, seeds):
            raise ValueError("repeat development role identities differ")
        # The two pilots share three development sources. A repeat adds no new seed.
        if pilot:
            for seed, hashes in zip(seeds, roles, strict=True):
                if shared.setdefault(seed, hashes) != hashes:
                    raise ValueError("shared pilot role identities differ")
        bindings[name] = _addresses(group, family, original, repeat)
    return bindings


def build_rows(ledger: _Row) -> list[_Row]:
    """Return public addresses only after both saved attempts agree for every cell."""
    view = build_view(ledger)
    try:
        return bind_cells(view["cells"], _bindings(ledger["original_inputs"]))
    except (AttributeError, IndexError, KeyError, OverflowError, RecursionError, TypeError) as exc:
        raise ValueError("malformed historical development role declaration") from exc
