"""Fixed TRAIN row packets through existing private BP rehearsal and return."""

from dataclasses import replace
import numpy as np
import pytest

from src.adapters import continuous_probe as probe
from src.adapters import numpy_continuous_bc as bp
from src.adapters.continuous_probe_rehearsal import _ProbeRehearsalBinding
from src.app.continuous_stream_rehearsal import ContinuousReplayPlan
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.core.continuous_demonstration import ContinuousEpisode, continuous_training_pairs
from src.core.cube_taskspace_state import cube_taskspace_spec
from src.core.pick_cube_action_history import ActionHistoryState, advance_action_history
from test_private_continuous_rehearsal import episode, plan, source


def budget(rows):
    return ToyBudgetSession(ToyExecutionBudget(max_replay_examples=rows), lambda: 0.0)


def bank():
    push, pick = episode("train", "push"), episode("train", "pick")

    def shifted(observation):
        return (observation[0] + 0.01, observation[1])

    return push, replace(
        pick,
        transitions=tuple(
            replace(
                row,
                observation=shifted(row.observation),
                next_observation=shifted(row.next_observation),
            )
            for row in pick.transitions
        ),
    )


@pytest.fixture(autouse=True)
def no_initialization(monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail("indexed rehearsal fixtures must use literal state and no RNG")

    monkeypatch.setattr(bp.NumpyContinuousBCLearner, "__init__", forbidden)
    monkeypatch.setattr(np.random, "default_rng", forbidden)


def test_should_use_ordered_original_rows_and_return_on_the_complete_train_episode(monkeypatch):
    owner, old, replay_budget = source(), bank(), budget(2)
    before = owner.snapshot_state()
    probe_plan = plan()
    fit_calls: list[tuple[np.ndarray, np.ndarray]] = []
    return_calls: list[tuple[np.ndarray, np.ndarray]] = []
    original_ggn = bp.NumpyContinuousBCLearner._apply_full_gauss_newton_batch
    original_sgd = bp.NumpyContinuousBCLearner.train_batch

    def fit(child, x, y):
        assert child is not owner and not fit_calls
        assert replay_budget.replay_examples_completed == 2
        fit_calls.append((x.copy(), y.copy()))
        return original_ggn(child, x, y)

    def return_train(child, x, y):
        assert child is not owner and not return_calls
        return_calls.append((x.copy(), y.copy()))
        return original_sgd(child, x, y)

    monkeypatch.setattr(bp.NumpyContinuousBCLearner, "_apply_full_gauss_newton_batch", fit)
    monkeypatch.setattr(bp.NumpyContinuousBCLearner, "train_batch", return_train)
    result = probe.run_continuous_probe(
        owner,
        probe_plan,
        training_readouts=old,
        replay_plan=ContinuousReplayPlan(1, 2, max_retained_rows=4),
        replay_episodes=old,
        replay_budget=replay_budget,
        replay_row_indices=((1,), (0,)),
        return_training=old[0],
    )
    assert result["complete"], (
        result.get("error"),
        result["probe"].get("error"),
        (result["return_phase"] or {}).get("error"),
    )
    selected = (*probe_plan.training.transitions, old[0].transitions[1], old[1].transitions[0])
    assert len(fit_calls) == len(return_calls) == 1
    np.testing.assert_array_equal(fit_calls[0][0], [row.observation for row in selected])
    np.testing.assert_array_equal(fit_calls[0][1], [row.action for row in selected])
    for actual, expected in zip(
        return_calls[0], continuous_training_pairs(old[0], role="train"), strict=True
    ):
        np.testing.assert_array_equal(actual, expected)
    replay = result["probe"]["rehearsal"]
    assert replay["mode"] == "joint_old_train_indexed"
    assert replay["bank_rows"] == 4 and replay["replay_rows_per_fit"] == 2
    assert replay["retained_numeric_bytes"] == 288
    assert replay["charged_exposures"] == replay_budget.replay_examples_completed == 2
    assert replay["joint_training_rows"] == 4
    assert replay["row_spans"] == [
        dict(role="probe_train", episode_id=probe_plan.training.episode_id, start=0, stop=2),
        dict(role="train", episode_id=old[0].episode_id, start=2, stop=3, source_row_indices=[1]),
        dict(role="train", episode_id=old[1].episode_id, start=3, stop=4, source_row_indices=[0]),
    ]
    assert result["probe"]["work"]["training_rows_completed"] == 4
    assert result["return_phase"]["work"]["training_rows_completed"] == 2
    assert result["return_phase"]["checkpoints"][-1]["scores"]["fresh"]["role"] == "probe_test"
    assert probe.same_continuous_state(owner.snapshot_state(), before)


def test_should_keep_causal_ts12_history_in_an_indexed_train_packet():
    def ts12(episode):
        def view(observation, state):
            return (*observation, *(0.0,) * 5, *state.previous_action, state.closing_count / 6)

        state = ActionHistoryState()
        rows = []
        for row in episode.transitions:
            executed = tuple(float(np.float32(axis)) for axis in row.action)
            returned = advance_action_history(state, executed)
            rows.append(
                replace(
                    row,
                    observation=view(row.observation, state),
                    next_observation=view(row.next_observation, returned),
                )
            )
            state = returned
        return replace(episode, spec=cube_taskspace_spec(), transitions=tuple(rows))

    old = ts12(bank()[0])
    binding = _ProbeRehearsalBinding(
        ts12(episode()),
        ts12(episode("probe_test")),
        ContinuousReplayPlan(1, 1),
        (old,),
        budget(1),
        (old,),
        row_indices=((1,),),
    )
    assert binding._joint.features[-1] == old.transitions[1].observation
    assert binding._joint.features[-1][7] == float(np.float32(old.transitions[0].action[0]))
    assert binding._joint.targets[-1] == old.transitions[1].action


def test_should_charge_only_one_selected_row_and_stop_before_an_unaffordable_fit(monkeypatch):
    owner, old, replay_budget = source(), bank()[0], budget(1)
    native_calls: list[int] = []
    original = bp.NumpyContinuousBCLearner._apply_full_gauss_newton_batch

    def fit(child, x, y):
        assert not native_calls and len(x) == 3
        native_calls.append(replay_budget.replay_examples_completed)
        return original(child, x, y)

    monkeypatch.setattr(bp.NumpyContinuousBCLearner, "_apply_full_gauss_newton_batch", fit)
    result = probe.run_continuous_probe(
        owner,
        plan(updates=2),
        training_readouts=(old,),
        replay_plan=ContinuousReplayPlan(1, 1),
        replay_episodes=(old,),
        replay_budget=replay_budget,
        replay_row_indices=((1,),),
    )
    assert result["complete"] is False and "max_replay_examples" in result["error"]
    assert native_calls == [1] and replay_budget.replay_examples_completed == 1
    assert result["rehearsal"]["bank_rows"] == 2
    assert result["rehearsal"]["charged_exposures"] == 1
    assert result["work"]["training_rows_completed"] == 3


@pytest.mark.parametrize("failure", ["selected", "paid"])
def test_should_refuse_replaced_indices_and_keep_paid_failed_selection(failure, monkeypatch):
    old, replay_budget = bank()[0], budget(1)
    binding = _ProbeRehearsalBinding(
        episode(),
        episode("probe_test"),
        ContinuousReplayPlan(1, 1),
        (old,),
        replay_budget,
        (old,),
        row_indices=((1,),),
    )
    if failure == "selected":
        binding.row_indices = ((0,),)

    def fail(_owner, x, _y):
        assert len(x) == 3 and failure == "paid"
        raise RuntimeError("literal indexed fit refusal")

    monkeypatch.setattr(bp.NumpyContinuousBCLearner, "_apply_full_gauss_newton_batch", fail)
    with pytest.raises(RuntimeError, match="original inputs changed|fit refusal"):
        binding.update(source(), np.asarray(binding.features), np.asarray(binding.targets))
    report = binding.report()
    expected = int(failure == "paid")
    assert report["charged_exposures"] == replay_budget.replay_examples_completed == expected
    assert report["native_attempts"] == expected and report["native_returns"] == 0
    assert report["row_spans"][1]["source_row_indices"] == [1]


@pytest.mark.parametrize(
    "indices", [(), ((),), ([0],), ((True,),), ((-1,),), ((2,),), ((1, 1),), ((1, 0),)]
)
def test_should_refuse_invalid_indices_before_a_charge(indices):
    old, replay_budget = bank()[0], budget(2)
    with pytest.raises(ValueError, match="indexed replay"):
        _ProbeRehearsalBinding(
            episode(),
            episode("probe_test"),
            ContinuousReplayPlan(1, 2),
            (old,),
            replay_budget,
            (old,),
            row_indices=indices,
        )
    assert replay_budget.replay_examples_completed == 0


@pytest.mark.parametrize("violation", ["role", "unlisted", "retention", "budget"])
def test_should_preserve_train_authority_and_separate_limits(violation):
    old, replay_budget = bank()[0], budget(1)
    episodes = (old,)
    readouts: tuple[ContinuousEpisode, ...] = (old,)
    indices: tuple[tuple[int, ...], ...] = ((0,),)
    replay_plan = ContinuousReplayPlan(1, 1)
    if violation == "role":
        episodes = (replace(old, role="probe_train"),)
    elif violation == "unlisted":
        readouts = ()
    elif violation == "retention":
        replay_plan = replace(replay_plan, max_retained_rows=1)
    else:
        indices = ((0, 1),)
    with pytest.raises(ValueError, match="TRAIN|retained row"):
        probe.run_continuous_probe(
            source(),
            plan(),
            training_readouts=readouts,
            replay_plan=replay_plan,
            replay_episodes=episodes,
            replay_budget=replay_budget,
            replay_row_indices=indices,
        )
    assert replay_budget.replay_examples_completed == 0
