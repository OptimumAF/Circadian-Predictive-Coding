"""Offline reference admission only. No upstream definition or native case runs."""

from hashlib import sha256
import json
from pathlib import Path
import sys
import tomllib

import pytest

from scripts import clm_reference_sources as refs
from scripts import run_clm_frozen_choice as choice
from scripts import run_clm_head_baseline as baseline

ROOT = Path(__file__).resolve().parents[1]
CLM = Path("artifacts/runs/native-decision-contracts-20261022/clm")
HEAD = CLM / "src__clm__heads.py"
LOSS = Path("artifacts/runs/clm-head-baseline-20261022/upstream-finetune.py")
SCHEMA = CLM / "src__clm__schema.py"
RECIPE = CLM / "train__embed_utils.py"


def test_checkout_pins_match_retained_sources_outside_working_tree(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    manifest = (refs._ARCHIVE / "SHA256SUMS").read_text(encoding="utf8").splitlines()
    definitions = {}

    def capture(module, filename, mode):
        definitions[filename] = [node.name for node in module.body]
        return compile(module, filename, mode)

    monkeypatch.setattr(refs, "compile", capture, raising=False)
    head, loss = refs.head_references()
    schema, recipe = refs.choice_references()
    for path, code, names in (
        (HEAD, head, ["make_head"]),
        (LOSS, loss, ["_clm_loss"]),
        (
            SCHEMA,
            schema,
            [
                "to_text",
                "state_text",
                "softmax",
                "confidence",
                "answer_from_probs",
                "answer_from_logits",
            ],
        ),
        (RECIPE, recipe, ["Recipe"]),
    ):
        retained = refs._ARCHIVE / f"{path}.txt"
        assert code.co_filename == str(retained)
        assert definitions[code.co_filename] == names
        digest = sha256(retained.read_bytes()).hexdigest()
        assert f"{digest}  {path.as_posix()}.txt" in manifest


@pytest.mark.parametrize("path", [HEAD, LOSS, SCHEMA, RECIPE])
@pytest.mark.parametrize("fault", ["missing", "changed", "swapped"])
def test_checkout_refuses_invalid_sources_even_with_local_copies(
    tmp_path, monkeypatch, path, fault
):
    archive = tmp_path / "archive"
    monkeypatch.chdir(tmp_path)
    for relative in (HEAD, LOSS, SCHEMA, RECIPE):
        content = (refs._ARCHIVE / f"{relative}.txt").read_bytes()
        relative.parent.mkdir(parents=True, exist_ok=True)
        relative.write_bytes(content)
        saved = archive / f"{relative}.txt"
        saved.parent.mkdir(parents=True, exist_ok=True)
        if relative != path:
            saved.write_bytes(content)
        elif fault == "changed":
            saved.write_bytes(content[:-1] + b"!")
        elif fault == "swapped":
            saved.write_bytes(
                (refs._ARCHIVE / f"{LOSS if path != LOSS else HEAD}.txt").read_bytes()
            )
    monkeypatch.setattr(refs, "_ARCHIVE", archive)
    with pytest.raises(FileNotFoundError if fault == "missing" else ValueError, match=path.name):
        (refs.head_references if path in (HEAD, LOSS) else refs.choice_references)()


def test_installed_layout_keeps_exact_legacy_paths_and_rejects_mutation(monkeypatch, tmp_path):
    packages = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf8"))["tool"][
        "setuptools"
    ]
    assert "scripts" in packages["packages"]
    assert all("pytest_recorded_drivers" not in p for p in packages["package-dir"].values())
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(refs, "_ARCHIVE", tmp_path / "absent")
    with pytest.raises(FileNotFoundError, match=HEAD.name):
        refs.head_references()
    for path in (HEAD, LOSS, SCHEMA, RECIPE):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT / "tools/pytest_recorded_drivers" / f"{path}.txt").read_bytes())
    assert [c.co_filename for c in refs.head_references() + refs.choice_references()] == [
        str(p) for p in (HEAD, LOSS, SCHEMA, RECIPE)
    ]
    # Reading only the longest valid prefix would accidentally admit this append.
    LOSS.write_bytes(LOSS.read_bytes() + b" ")
    with pytest.raises(ValueError, match="source mismatch"):
        refs.head_references()
    RECIPE.write_bytes(RECIPE.read_bytes() + b" ")
    with pytest.raises(ValueError, match="source mismatch"):
        refs.choice_references()


def test_preflight_checks_bytes_before_parsing_and_never_reopens(monkeypatch, tmp_path):
    monkeypatch.setattr(refs, "_ARCHIVE", tmp_path)
    path = tmp_path / "fixture.py.txt"
    data = b"raise AssertionError()\ndef eligible(): pass\nclass Extra: pass\n"
    path.write_bytes(data)
    expected = sha256(data).hexdigest()
    parse = refs.ast.parse

    def replace_after_read(source, **kwargs):
        path.write_bytes(b"def changed(): pass")
        return parse(source, **kwargs)

    monkeypatch.setattr(refs.ast, "parse", replace_after_read)
    result = refs._definitions(Path("fixture.py"), expected, {"eligible"})
    assert result.co_names == ("eligible",)
    path.write_bytes(b"\xff")
    with pytest.raises(ValueError, match="source mismatch"):
        refs._definitions(Path("fixture.py"), expected, {"eligible"})


@pytest.mark.parametrize(
    "definition", ["class foo: pass", "def other(): pass", "def foo(): pass\ndef foo(): pass"]
)
def test_selection_requires_exact_definition_kinds_and_counts(monkeypatch, tmp_path, definition):
    monkeypatch.setattr(refs, "_ARCHIVE", tmp_path)
    data = definition.encode()
    (tmp_path / "fixture.py.txt").write_bytes(data)
    with pytest.raises(ValueError, match="missing or duplicate"):
        refs._definitions(Path("fixture.py"), sha256(data).hexdigest(), {"foo"})


@pytest.mark.parametrize("runner", [baseline, choice])
def test_missing_sources_leave_failure_receipt_before_optional_work(monkeypatch, tmp_path, runner):
    first = HEAD if runner is baseline else SCHEMA
    staged = tmp_path / f"{first}.txt"
    staged.parent.mkdir(parents=True)
    staged.write_bytes((refs._ARCHIVE / f"{first}.txt").read_bytes())
    monkeypatch.setattr(refs, "_ARCHIVE", tmp_path)

    def deny_optional_import(*args, **kwargs):
        pytest.fail("reached an optional import before checking both references")

    for name in (
        "torch",
        "transformers",
        "src.adapters.clm_head_learner",
        "src.adapters.clm_decision",
    ):
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setattr(baseline, "require_torch", deny_optional_import)
    monkeypatch.setattr(choice, "load_local_clm", deny_optional_import)
    output = tmp_path / "incomplete.json"
    args = ["runner", "--output", str(output)]
    if runner is choice:
        args += ["--model-dir", "unused", "--head", "unused"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(FileNotFoundError):
        runner.main()
    receipt = output.read_bytes()
    assert json.loads(receipt)["complete"] is False
    assert "FileNotFoundError" in json.loads(receipt)["error"]
    with pytest.raises(ValueError, match="refusing to replace"):
        runner.main()
    assert output.read_bytes() == receipt
