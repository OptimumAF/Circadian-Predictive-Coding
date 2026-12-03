"""Literal end-to-end games on both ordinary recurring fit prefixes."""

from dataclasses import replace
from typing import Any

import pytest

from scripts import run_minigrid_linear_fit_control as stream
from src.adapters import minigrid_policy_evaluation as evaluation
from src.adapters.minigrid_context_linear_learner import (
    ContextLinearLearner,
    ContextLinearTrainingSnapshot,
)
from src.core.minigrid_key_door import predefined_layouts, predefined_recurring_train_layout
from test_context_linear_causal_games import PhaseEnvironment, budget, state
from test_recurring_current_control import bind_ports, sources


@pytest.mark.parametrize("current_only", [False, True])
def test_should_play_only_fixed_train_games_from_completed_recurring_fits(
    monkeypatch, current_only
):
    predict = ContextLinearLearner.predict
    fits = bind_ports(monkeypatch)
    prefixes: list[tuple[tuple[int, ContextLinearTrainingSnapshot], ...]] = []
    final: list[ContextLinearTrainingSnapshot] = []
    work: dict[str, Any] = {}
    monkeypatch.setattr(PhaseEnvironment, "work", work)
    monkeypatch.setattr(evaluation, "MiniGridKeyDoor", PhaseEnvironment)
    result = stream.run_context_linear_stream(
        sources(),
        recurring_catalogue=True,
        retain_arrived=not current_only,
        recurring_current_only=current_only,
        recurring_checkpoint_observer=prefixes.append,
        endpoint_observer=final.append,
    )
    assert result["status"] == "complete", result["reason"]
    assert len(result["committed_receipts"]) == len(fits["fits"]) == 10
    assert result["score_calls_completed"] == 48 and work == {}
    assert len(prefixes) == len(final) == 1
    # Run the frozen predictor, with no numerical solver or TRAIN predictor stub.
    monkeypatch.setattr(ContextLinearLearner, "predict", predict)
    owner, session = ContextLinearLearner(), budget()
    before = owner.snapshot_state()
    schedule = [*prefixes[0], (10, final[0])]
    expected = [(2, 18), (6, 108), (8, 180), (10, 252)]
    layout_plan = [
        (layout, cue, "train")
        for layout in (predefined_recurring_train_layout(), predefined_layouts()[0])
        for cue in ("blue", "red")
    ]
    for (n, saved), (updates, rows) in zip(schedule, expected, strict=True):
        assert n == updates
        start = len(work.get("environments", ()))
        prefix_options = {"recurring_prefix": True} if n != 10 else {}
        games = evaluation.evaluate_context_linear_stream_checkpoint(
            owner,
            saved,
            budget=session,
            check_boundary=lambda: None,
            recurring_catalogue=True,
            **prefix_options,
        )
        assert games["status"] == "complete" and games["state_unchanged"] is True
        assert games["role"] == (
            "knownTRAIN_GA_return" if n == 10 else "knownTRAIN_GA_recurring_prefix"
        )
        assert games["updates"] == games["source_fit_calls"] == updates
        assert games["source_fit_rows"] == rows
        assert games["new_fit_calls"] == games["new_optimizer_updates"] == 0
        assert games["scores"] == [] and games["work"]["raw_score_forwards_attempted"] == 0
        assert games["work"]["environment_steps_returned"] == 8
        environments = work["environments"][start:]
        assert [(env.layout, env.cue, env.role) for env in environments] == layout_plan
        assert all(env.closed and env.seed == 17 and env.max_steps == 16 for env in environments)
        assert [
            (episode["context"], episode["cue"], episode["source_role"])
            for episode in games["episodes"]
        ] == [(layout.context, cue, role) for layout, cue, role in layout_plan]
    assert len(fits["fits"]) == 10 and owner.snapshot_state() == before
    assert session.updates_completed == session.replay_examples_completed == 0


@pytest.mark.parametrize(
    "fault", ["point", "final", "rows", "head", "failed", "flag", "lane", "development", "default"]
)
def test_should_refuse_incompatible_recurring_prefix_before_game_loop(monkeypatch, fault):
    saved = state()
    options: dict[str, Any] = {"recurring_catalogue": True, "recurring_prefix": True}
    if fault == "point":
        saved = replace(saved, completed_updates=4, training_examples=54)
    elif fault == "final":
        saved = replace(saved, completed_updates=10, training_examples=252)
    elif fault == "rows":
        saved = replace(saved, training_examples=19)
    elif fault == "head":
        head = saved.heads[0]
        assert head is not None
        saved = replace(
            saved, heads=(replace(head, fit_rows=8, singular_values=(0.0,) * 8), saved.heads[1])
        )
    elif fault == "failed":
        saved = replace(saved, failed_work=(1, 9, 0, 0, True))
    elif fault == "flag":
        options["recurring_prefix"] = 1
    elif fault == "lane":
        options["recurring_catalogue"] = False
    elif fault == "development":
        options["development_a4"] = True
    else:
        options.pop("recurring_prefix")
    monkeypatch.setattr(evaluation, "_run_checkpoint", lambda *a, **k: pytest.fail("loop reached"))
    with pytest.raises(ValueError, match="checkpoint fit/row geometry|ordinary recurring TRAIN"):
        evaluation.evaluate_context_linear_stream_checkpoint(
            ContextLinearLearner(), saved, budget=budget(), check_boundary=lambda: None, **options
        )
