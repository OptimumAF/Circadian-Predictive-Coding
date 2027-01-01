"""Preflight the exact upstream definitions used by two bounded CLM checks.

The source copies are covered by THIRD_PARTY_NOTICES.md. Only the reviewed
definitions are compiled, and callers own the original execution limits.
"""

from __future__ import annotations

import ast
from hashlib import sha256
from pathlib import Path
from types import CodeType

# Why: the external stage and its checksum list are mutable. Bind each role to
# the reviewed bytes, without executing either tree's imports or entry points.
_ARCHIVE = Path(__file__).resolve().parents[1] / "tools/pytest_recorded_drivers"
_CLM = Path("artifacts/runs/native-decision-contracts-20261022/clm")
_LOSS = Path("artifacts/runs/clm-head-baseline-20261022/upstream-finetune.py")


def _definitions(
    relative: Path,
    expected: str,
    names: set[str],
    *,
    recipe: bool = False,
    undecorated: bool = False,
) -> CodeType:
    # A source checkout carries .py.txt copies. Installed scripts retain their
    # original artifacts/runs paths relative to the working directory.
    path = _ARCHIVE / f"{relative}.txt" if _ARCHIVE.is_dir() else relative
    with path.open("rb") as stream:
        data = stream.read(40_080)  # The longest pinned file is 40,079 bytes.
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"CLM reference source mismatch: {path.name}")
    tree = ast.parse(data.decode("utf8"), filename=str(path))
    selected = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef if recipe else ast.FunctionDef) and node.name in names
    ]
    if len(selected) != len(names) or {node.name for node in selected} != names:
        raise ValueError(f"missing or duplicate CLM reference definition: {path.name}")
    if undecorated and any(node.decorator_list for node in selected):
        raise ValueError(f"decorated CLM reference definition: {path.name}")
    body: list[ast.stmt] = list(selected)
    return compile(ast.Module(body=body, type_ignores=[]), str(path), "exec")


def head_factory_reference() -> CodeType:
    """Return the factory alone for the frozen readout fixture."""
    return _definitions(
        _CLM / "src__clm__heads.py",
        "3f3b880e940a47b45879614b140fd873f7de9b13ccb8254b07989af7ea92e093",
        {"make_head"},
        undecorated=True,
    )


def head_references() -> tuple[CodeType, CodeType]:
    """Return only the released head factory and paired-group loss."""
    return (
        head_factory_reference(),
        _definitions(
            _LOSS,
            "4917046b1b38f4ce3602b039b85dc7f238263b87f040793f6b12446a271bb9d6",
            {"_clm_loss"},
            undecorated=True,
        ),
    )


def choice_schema_reference(*, include_text: bool) -> CodeType:
    """Limit score-only parity checks to the four response helpers they need."""
    names = {"softmax", "confidence", "answer_from_probs", "answer_from_logits"}
    if include_text:
        names.update({"to_text", "state_text"})
    return _definitions(
        _CLM / "src__clm__schema.py",
        "52cec58afbf49ad7b7aa6bdb7e7476ee42bf3fd7a2703d44319dc4b565987335",
        names,
    )


def recipe_reference() -> CodeType:
    """Return only the plain-text token recipe."""
    return _definitions(
        _CLM / "train__embed_utils.py",
        "e20962d041f66081c23d45195bbc6944f94b511a87e452e100e78d5c77705842",
        {"Recipe"},
        recipe=True,
    )


def choice_references() -> tuple[CodeType, CodeType]:
    """Return only the inspected response helpers and plain-text token recipe."""
    return choice_schema_reference(include_text=True), recipe_reference()
