"""Reject malformed replay provenance before any work, using inert receipt fixtures."""

from dataclasses import replace

import pytest
import test_clm_replay_history as history

from src.app.clm_replay_candidate import run_clm_replay_candidate

admission = history.admission
_LIMIT = "é" * 64  # 128 UTF-8 bytes.


class _Alias(str):
    pass


@pytest.mark.parametrize(
    "version",
    ["", " \t", " original", "original\u00a0", _Alias("original"), None],
)
def test_receipt_requires_a_native_identifier_at_construction(admission, version) -> None:
    _, batch = admission
    row = history.origin("A", "first", 5, batch)
    with pytest.raises(ValueError, match="learner_version"):
        replace(row, receipt=replace(row.receipt, learner_version=version))


def test_receipt_limit_counts_encoded_bytes_instead_of_characters(admission) -> None:
    _, batch = admission
    row = history.origin("A", "first", 5, batch)
    with pytest.raises(ValueError, match="metadata allowance"):
        replace(row, receipt=replace(row.receipt, learner_version=_LIMIT + "x"))


@pytest.mark.parametrize(
    ("declared", "saved", "reason"),
    [
        ("", "", "source_version"),
        (" original ", " original ", "source_version"),
        (_Alias("original"), "original", "source_version"),
        ("original", _Alias("original"), "learner_version"),
    ],
)
def test_equal_versions_cannot_bypass_identifier_checks_before_replay(
    admission, declared, saved, reason
) -> None:
    options, batch = admission

    class Opaque:
        def __getattribute__(self, name):
            raise AssertionError("feature access before replay identifier admission")

    sealed = Opaque()
    batch = replace(batch, states=sealed, actions=sealed)
    first = history.origin("A", "first", 5, batch)
    last = history.origin("B", "last", 9, batch)
    # The plan uses only the first origin. Even the unused receipt must survive
    # admission again after construction, before the first feature scan.
    options["plan"] = (0, 0, 0)
    options["source_version"] = declared
    if saved != "original":
        object.__setattr__(first.receipt, "learner_version", saved)
    object.__setattr__(last.receipt, "learner_version", saved)
    assert last.receipt.learner_version == declared

    with pytest.raises(ValueError, match=reason):
        run_clm_replay_candidate(history=(first, last), **options)

    for name in ("candidate_factory", "before_step", "save"):
        options[name].assert_not_called()
    assert options["report"] == {}
    for budget in (options["budget"], options["replay_budget"]):
        assert budget.updates_completed == budget.replay_examples_completed == 0


def test_exact_utf8_limit_reaches_only_the_inert_factory_sentinel(admission) -> None:
    options, batch = admission
    row = history.origin("A", "first", 5, batch)
    row = replace(row, receipt=replace(row.receipt, learner_version=_LIMIT))
    options.update(source_version=_LIMIT, plan=(0, 0, 0))

    with pytest.raises(RuntimeError, match="factory sentinel"):
        run_clm_replay_candidate(history=(row,), **options)

    options["candidate_factory"].assert_called_once()
    assert options["report"]["origins"][0]["receipt"]["learner_version"] == _LIMIT
    assert options["budget"].updates_completed == 0
    assert options["replay_budget"].replay_examples_completed == 0
