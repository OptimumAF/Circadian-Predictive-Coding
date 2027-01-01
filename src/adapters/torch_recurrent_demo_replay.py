"""One opt-in mean-CE replay update on a complete retained TRAIN demonstration.

The caller supplies the selection, an independent source witness and an existing
finite replay budget. Use an exclusively owned recurrent candidate. No retention
policy, wake dispatch, live activation, environment or policy-gradient replay.
"""

from typing import Any

import numpy as np

from src.adapters.torch_recurrent_learner import (
    TorchRecurrentLearner,
    TorchRecurrentSnapshot,
    _capture,
    _count,
    _features,
    _forward,
    _restore,
)
from src.adapters.torch_recurrent_reward import _same_snapshot
from src.adapters.torch_recurrent_truncated_reward import _windowed_forward
from src.app.toy_execution_budget import ToyBudgetSession
from src.core.coupled_energy import Array
from src.core.demonstration_episode import (
    DemonstrationEpisode,
    EpisodeReplaySchema,
    copy_episode,
    decode_episode,
    episode_arrays,
)
from src.core.learner_ports import TrainingDiagnostic, TrainingUpdateFailed
from src.shared.torch_runtime import require_torch

TORCH_RECURRENT_TRUNCATED_REPLAY_CE_ID = "torch_recurrent_demo_replay_truncated_ce_mean_v1"
_Work = dict[str, int | bool]
_Payload = tuple[dict[str, Any], Any, int, int]


def _admit(
    encoded: Array,
    dummy: Array,
    schema: EpisodeReplaySchema,
    expected: DemonstrationEpisode,
    episode_id: str,
    context: str,
) -> DemonstrationEpisode:
    # Why: decoding reconstructs TRAIN. A row alone cannot prove its source role,
    # and a different valid packet can have the same episode ID and context.
    source = copy_episode(expected)
    if (
        source.role != "train"
        or type(episode_id) is not str
        or type(context) is not str
        or source.episode_id != episode_id
        or source.context != context
    ):
        raise ValueError("require the selected TRAIN identity and context")
    selected = decode_episode(encoded, dummy, schema)
    if selected != source:
        raise ValueError("retained demonstration differs from the complete TRAIN witness")
    return selected


def _charge(budget: ToyBudgetSession, rows: int) -> tuple[int, int]:
    if type(budget) is not ToyBudgetSession:
        raise ValueError("require the original replay budget session")
    budget.before_sleep()
    paid, remaining = budget.replay_examples_completed, budget.remaining_replay_examples
    if type(paid) is not int or paid < 0 or type(remaining) is not int:
        raise ValueError("replay requires a valid clock and finite example allowance")
    if remaining < rows:
        budget.stop_replay()
    budget.record_replay(rows)
    return paid + rows, remaining - rows


def _work(rows: int, unroll: int) -> _Work:
    windows = (rows + unroll - 1) // unroll
    work: _Work = dict(
        rows_charged=rows, windows_planned=windows, cuts_planned=windows - 1, published=False
    )
    phases = ("snapshot", "restore", "forward", "loss", "backward", "step", "capture", "recheck")
    for phase in phases:
        work[phase + "_attempted"] = work[phase + "_returned"] = 0
    return work


def _check_debit(budget: ToyBudgetSession, expected: tuple[int, int]) -> None:
    # Why: the remaining allowance clamps at zero, so it can hide overspend.
    paid, remaining = budget.replay_examples_completed, budget.remaining_replay_examples
    if type(paid) is not int or type(remaining) is not int or (paid, remaining) != expected:
        raise ValueError("replay debit differs from admitted row count")


def _stage(
    learner: TorchRecurrentLearner, selected: DemonstrationEpisode, unroll: int, work: _Work
) -> tuple[TrainingDiagnostic, _Payload, TorchRecurrentSnapshot]:
    work["snapshot_attempted"] = 1
    saved = learner.snapshot_state()
    work["snapshot_returned"] = 1
    policy = saved.policy
    features, actions = episode_arrays(selected)
    values = _features(features, policy)
    updates = saved.completed_updates + 1
    examples = saved.training_examples + len(features)
    _count(updates, "completed_updates")
    _count(examples, "training_examples")
    work["restore_attempted"] = 1
    parameters, optimizer = _restore(saved)
    work["restore_returned"] = 1
    torch = require_torch()
    optimizer.zero_grad(set_to_none=True)
    work["forward_attempted"] = 1
    if unroll >= len(features):
        hidden = torch.zeros((1, policy.hidden_dim), dtype=torch.float32, device="cpu")
        logits, _ = _forward(parameters, values, hidden)
    else:
        logits = _windowed_forward(parameters, values, policy.hidden_dim, unroll)
    work["forward_returned"] = 1
    # Why: averaging per-window means would overweight a shorter final window.
    labels = torch.from_numpy(actions[:, 0].astype(np.int64))
    work["loss_attempted"] = 1
    loss = torch.nn.functional.cross_entropy(logits, labels, reduction="mean")
    work["loss_returned"] = 1
    diagnostic = TrainingDiagnostic(TORCH_RECURRENT_TRUNCATED_REPLAY_CE_ID, float(loss.item()))
    work["backward_attempted"] = 1
    loss.backward()
    work["backward_returned"] = 1
    work["step_attempted"] = 1
    optimizer.step()
    work["step_returned"] = 1
    work["capture_attempted"] = 1
    _capture(parameters, optimizer, policy, updates, examples)
    work["capture_returned"] = 1
    return diagnostic, (parameters, optimizer, updates, examples), saved


def train_truncated_replay_episode(
    learner: TorchRecurrentLearner,
    encoded: Array,
    dummy: Array,
    schema: EpisodeReplaySchema,
    *,
    expected: DemonstrationEpisode,
    expected_episode_id: str,
    expected_context: str,
    unroll: int,
    replay_budget: ToyBudgetSession,
) -> TrainingDiagnostic:
    """Precharge one complete TRAIN sequence and publish one validated staged update."""
    if type(unroll) is not int or not 1 <= unroll <= 16:
        raise ValueError("unroll must be a native integer in 1..16")
    selected = _admit(encoded, dummy, schema, expected, expected_episode_id, expected_context)
    rows = len(selected.transitions)
    if type(learner) is not TorchRecurrentLearner:
        raise ValueError("replay requires an exact TorchRecurrentLearner")
    policy = learner.policy
    if (
        selected.num_classes != policy.num_classes
        or len(selected.transitions[0].observation) != policy.feature_dim
        or rows > policy.max_episode_steps
    ):
        raise ValueError("replay episode geometry differs from the bound learner")
    owner = learner._payload
    work = _work(rows, unroll)
    debit = _charge(replay_budget, rows)
    try:
        if learner._payload is not owner or learner.policy != policy:
            raise ValueError("replay owner changed at admission")
        _check_debit(replay_budget, debit)
        diagnostic, candidate, saved = _stage(learner, selected, unroll, work)
        replay_budget.before_sleep()
        _check_debit(replay_budget, debit)
        current = _admit(encoded, dummy, schema, expected, expected_episode_id, expected_context)
        if current != selected:
            raise ValueError("replay input changed during staging")
        work["recheck_attempted"] = 1
        unchanged = _same_snapshot(saved, learner.snapshot_state())
        work["recheck_returned"] = 1
        # Revalidation and the detached snapshot can exhaust the original session.
        replay_budget.before_final()
        _check_debit(replay_budget, debit)
        if not unchanged or learner._payload is not owner or learner.policy != policy:
            raise ValueError("original recurrent owner changed before publication")
    except Exception as error:
        work["failure_work_may_be_unobserved"] = True
        raise TrainingUpdateFailed(
            "charged demonstration replay stopped before publication",
            TORCH_RECURRENT_TRUNCATED_REPLAY_CE_ID,
            work,
        ) from error
    learner._payload = candidate
    return diagnostic
