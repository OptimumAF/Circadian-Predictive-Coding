"""Owned TRAIN readouts on frozen recurrent features; no SGD or new math.

Array ports rely on their caller's TRAIN release; complete episode ports enforce
the role. Predictions use actual raw frames only. A live session recomputes its
bounded prefix through the existing zero-reset activation reader, paying every
forward rather than introducing another recurrent-state implementation.
"""

from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from typing import Callable

import numpy as np

from src.adapters import minigrid_public_cue_recurrent_learner as public
from src.adapters.torch_activation_diagnostics import read_native_activations
from src.app.coupled_attribution import _same_value as _same_state
from src.core.categorical_linear_fit import (
    CategoricalLinearFit,
    fit_categorical_linear,
    predict_categorical_linear,
)
from src.core.categorical_probability_scores import (
    validate_class_targets,
    validate_class_probabilities,
)
from src.core.demonstration_episode import DemonstrationEpisode, copy_episode, episode_arrays
from src.core.learner_ports import TrainingDiagnostic, TrainingUpdateFailed

METHOD = "recurrent_readout_fit"
DEFINITION = "frozen_recurrent_readout_squared_error_sum_v1"
FAILURE = "frozen_recurrent_readout_failed_work_v1"
MAX_EPISODE_ROWS = 16
MAX_JOINT_EPISODES = 3


@dataclass(frozen=True)
class RecurrentReadoutPolicy:
    source_policy: public.PublicCueRecurrentPolicy = public.PublicCueRecurrentPolicy()
    joint_episodes: bool = False

    def __post_init__(self) -> None:
        source = public.copy_policy(self.source_policy)
        if source != public.PublicCueRecurrentPolicy():
            raise ValueError("readout control requires original frozen raw148/H8/K7/seed17 policy")
        if type(self.joint_episodes) is not bool:
            raise ValueError("joint recurrent readout mode requires an exact bool")
        object.__setattr__(self, "source_policy", source)

    @property
    def method(self) -> str:
        return METHOD

    @property
    def feature_dim(self) -> int:
        return 148

    @property
    def num_classes(self) -> int:
        return 7


@dataclass(frozen=True)
class ReadoutFailure:
    feature_calls_attempted: int = 0
    feature_calls_returned: int = 0
    feature_rows_attempted: int = 0
    feature_rows_returned: int = 0
    fit_calls_attempted: int = 0
    fit_calls_returned: int = 0
    fit_rows_attempted: int = 0
    fit_rows_returned: int = 0


@dataclass(frozen=True)
class RecurrentReadoutSnapshot:
    policy: RecurrentReadoutPolicy
    native: public.PublicCueRecurrentSnapshot
    readouts: tuple[CategoricalLinearFit | None, CategoricalLinearFit | None] = (None, None)
    fit_updates: tuple[int, int] = (0, 0)
    fit_rows: tuple[int, int] = (0, 0)
    failure: ReadoutFailure | None = None

    @property
    def completed_updates(self) -> int:
        return sum(self.fit_updates)

    @property
    def training_examples(self) -> int:
        return sum(self.fit_rows)


def copy_snapshot(state: RecurrentReadoutSnapshot) -> RecurrentReadoutSnapshot:
    public._record(state, RecurrentReadoutSnapshot)
    public._record(state.policy, RecurrentReadoutPolicy)
    policy = replace(state.policy)
    feature_call_limit = MAX_JOINT_EPISODES if policy.joint_episodes else 1
    fit_row_limit = MAX_EPISODE_ROWS * feature_call_limit
    native = public.copy_snapshot(state.native)
    if (
        native.policy != policy.source_policy
        or native.failed_work is not None
        or native.completed_updates
        or native.training_examples
    ):
        raise ValueError("readout source must remain the original unfitted recurrent state")
    for values in (state.readouts, state.fit_updates, state.fit_rows):
        if type(values) is not tuple or len(values) != 2:
            raise ValueError("readout state requires two exact cue fields")
    for model, updates, rows in zip(state.readouts, state.fit_updates, state.fit_rows, strict=True):
        if (
            type(updates) is not int
            or type(rows) is not int
            or not 0 <= updates <= rows <= fit_row_limit * updates <= 2**53 - 1
        ):
            raise ValueError("readout fit clocks differ from complete bounded episodes")
        if not updates:
            if model is not None or rows:
                raise ValueError("unfitted readout must be empty")
        else:
            if type(model) is not CategoricalLinearFit:
                raise ValueError("fitted readout requires the exact immutable core fit")
            model.__post_init__()
            if (
                model.feature_dim != 8
                or model.num_classes != 7
                or not 1 <= model.fit_rows <= min(rows, fit_row_limit)
            ):
                raise ValueError("readout geometry differs from frozen H8/K7 features")
    if max(state.completed_updates, state.training_examples) > 2**53 - 1:
        raise ValueError("aggregate readout counters overflow")
    if state.failure is not None:
        public._record(state.failure, ReadoutFailure)
        w = asdict(state.failure)
        for name, call_limit, rows_per_call in (
            ("feature", feature_call_limit, MAX_EPISODE_ROWS),
            ("fit", 1, fit_row_limit),
        ):
            calls_attempted, calls_returned = (
                w[f"{name}_calls_{s}"] for s in ("attempted", "returned")
            )
            rows_attempted, rows_returned = (
                w[f"{name}_rows_{s}"] for s in ("attempted", "returned")
            )
            if not (
                type(calls_attempted) is int
                and type(calls_returned) is int
                and 0 <= calls_returned <= calls_attempted <= call_limit
                and calls_attempted - calls_returned <= 1
            ):
                raise ValueError("invalid permanent failed readout calls")
            if not (
                type(rows_attempted) is int
                and type(rows_returned) is int
                and calls_attempted <= rows_attempted <= rows_per_call * calls_attempted
                and calls_returned <= rows_returned <= rows_per_call * calls_returned
                and calls_attempted - calls_returned
                <= rows_attempted - rows_returned
                <= rows_per_call * (calls_attempted - calls_returned)
            ):
                raise ValueError("invalid permanent failed readout rows")
        failure = state.failure
        if failure.fit_calls_attempted and (
            not failure.feature_calls_returned
            or failure.feature_calls_attempted != failure.feature_calls_returned
            or failure.fit_rows_attempted != failure.feature_rows_returned
        ):
            raise ValueError("fit must account for all returned feature rows")
    return RecurrentReadoutSnapshot(
        policy, native, deepcopy(state.readouts), state.fit_updates, state.fit_rows, state.failure
    )


def _owners(state: RecurrentReadoutSnapshot) -> tuple[int, ...]:
    # Fixed class-specific ownership, including cold native tensors/containers.
    refs = [
        state,
        state.policy,
        state.policy.source_policy,
        state.policy.source_policy.native_policy,
        state.native,
        state.native.policy,
        state.native.policy.native_policy,
        state.native.heads,
        state.readouts,
        state.fit_updates,
        state.fit_rows,
        state.failure,
    ]
    for head in state.native.heads:
        refs.extend(
            (
                head,
                head.policy,
                head.parameters,
                head.gradients,
                head.optimizer_state,
                head.optimizer_state["state"],
                head.optimizer_state["param_groups"],
            )
        )
        refs.extend(head.parameters.values())
        for group in head.optimizer_state["param_groups"]:
            refs.extend((group, group["params"]))
    for model in state.readouts:
        if model is not None:
            refs.extend((model, model.coefficients, *model.coefficients))
    return tuple(id(value) for value in refs)


def _failed(state: RecurrentReadoutSnapshot, work: ReadoutFailure) -> TrainingUpdateFailed:
    return TrainingUpdateFailed(
        "readout owner has permanently failed paid work",
        FAILURE,
        dict(
            asdict(work),
            committed_updates=state.completed_updates,
            committed_rows=state.training_examples,
            failure_work_may_be_unobserved=True,
        ),
    )


class RecurrentReadoutLearner:
    """One frozen feature source and two independently owned fitted readouts."""

    def __init__(self, policy: RecurrentReadoutPolicy = RecurrentReadoutPolicy()) -> None:
        public._record(policy, RecurrentReadoutPolicy)
        policy = replace(policy)
        native = public.PublicCueRecurrentLearner(policy.source_policy).snapshot_state()
        self._terminal: tuple[ReadoutFailure, int, int] | None = None
        self._seal(RecurrentReadoutSnapshot(policy, native))

    def _seal(
        self, state: RecurrentReadoutSnapshot, check: Callable[[], None] | None = None
    ) -> None:
        owned = copy_snapshot(state)
        expected = deepcopy(owned)
        if check is not None:
            check()
        self._state, self._expected, self._pins = owned, expected, _owners(owned)

    def _check(self) -> None:
        if _owners(self._state) != self._pins or not _same_state(self._state, self._expected):
            raise ValueError("original readout state or owner was changed or replaced")

    def _ready(self) -> RecurrentReadoutSnapshot:
        if self._terminal is not None:
            work, updates, rows = self._terminal
            raise TrainingUpdateFailed(
                "readout owner permanently failed",
                FAILURE,
                dict(
                    asdict(work),
                    committed_updates=updates,
                    committed_rows=rows,
                    failure_work_may_be_unobserved=True,
                ),
            )
        state = self.snapshot_state()
        if state.failure is not None:
            raise _failed(state, state.failure)
        return state

    @property
    def policy(self) -> RecurrentReadoutPolicy:
        return replace(self._state.policy)

    @property
    def completed_updates(self) -> int:
        return self._state.completed_updates

    @property
    def training_examples(self) -> int:
        return self._state.training_examples

    def snapshot_state(self) -> RecurrentReadoutSnapshot:
        self._check()
        if self._terminal is not None:
            work, updates, rows = self._terminal
            if (
                self._state.failure != work
                or self._state.completed_updates != updates
                or self._state.training_examples != rows
            ):
                raise ValueError(
                    "failed readout capture is unavailable; paid work remains terminal"
                )
        saved = copy_snapshot(self._state)
        self._check()
        if not _same_state(saved, self._expected):
            raise ValueError("snapshot copy changed the readout state")
        return saved

    def restore_state(self, state: RecurrentReadoutSnapshot) -> None:
        before = self._ready()
        saved = copy_snapshot(state)
        if saved.policy != before.policy or not _same_state(saved.native, before.native):
            raise ValueError("restore cannot change the frozen recurrent representation")
        self._seal(saved, self._check)

    def fork(self) -> "RecurrentReadoutLearner":
        state = self._ready()
        child = object.__new__(RecurrentReadoutLearner)
        child._terminal = None
        child._seal(state)
        self._check()
        return child

    def train_batch(self, features: np.ndarray, targets: np.ndarray) -> TrainingDiagnostic:
        before = self._ready()
        return self._train_sequences(before, ((features, targets),))

    def train_joint_episodes(
        self, episodes: tuple[DemonstrationEpisode, ...]
    ) -> TrainingDiagnostic:
        """Refit one head from 2–3 already released, distinct same-cue TRAIN episodes.

        The caller owns arrival and reuse authorization. This operation retains
        only the fitted readout and work counters, with no implicit episode bank.
        """
        before = self._ready()
        if not before.policy.joint_episodes:
            raise ValueError("joint fitting requires the explicit joint readout policy")
        if type(episodes) is not tuple or not 2 <= len(episodes) <= MAX_JOINT_EPISODES:
            raise ValueError("joint fitting requires two or three complete TRAIN episodes")
        saved = tuple(copy_episode(episode) for episode in episodes)
        if len({episode.episode_id for episode in saved}) != len(saved) or any(
            episode.role != "train" or episode.num_classes != 7 for episode in saved
        ):
            raise ValueError("joint fitting requires distinct-ID complete K7 TRAIN episodes")
        return self._train_sequences(before, tuple(episode_arrays(episode) for episode in saved))

    def _train_sequences(
        self,
        before: RecurrentReadoutSnapshot,
        inputs: tuple[tuple[np.ndarray, np.ndarray], ...],
    ) -> TrainingDiagnostic:
        failure_baseline = deepcopy(before)
        raw_sequences = tuple(public._raw(features) for features, _ in inputs)
        selected = public._cue(raw_sequences[0][0])
        for raw, (_, targets) in zip(raw_sequences, inputs, strict=True):
            if public._cue(raw[0]) != selected:
                raise ValueError("joint fit requires episodes from the same initial public cue")
            public._consistent_cues(raw, selected)
            validate_class_targets(targets, len(raw), 7)
        label_sequences = tuple(targets.copy() for _, targets in inputs)
        raw_pins = tuple(raw.copy() for raw in raw_sequences)
        label_pins = tuple(labels.copy() for labels in label_sequences)
        inputs_pin = tuple(zip(raw_pins, label_pins, strict=True))
        labels = (
            label_sequences[0] if len(label_sequences) == 1 else np.concatenate(label_sequences)
        )
        labels_pin = labels.copy()
        owner = self._state
        work = ReadoutFailure()

        def guard():
            self._check()
            if (
                self._state is not owner
                or not _same_state(before, self._expected)
                or not _same_state(
                    (inputs, raw_sequences, label_sequences, labels),
                    (inputs_pin, raw_pins, label_pins, labels_pin),
                )
            ):
                raise ValueError("readout TRAIN input or original owner changed")

        try:
            hidden_sequences = []
            for raw in raw_sequences:
                work = replace(
                    work,
                    feature_calls_attempted=work.feature_calls_attempted + 1,
                    feature_rows_attempted=work.feature_rows_attempted + len(raw),
                )
                features = read_native_activations(before.native.heads[selected], raw)
                work = replace(
                    work,
                    feature_calls_returned=work.feature_calls_returned + 1,
                    feature_rows_returned=work.feature_rows_returned + len(raw),
                )
                guard()
                if (
                    type(features) is not np.ndarray
                    or features.dtype != np.float64
                    or features.shape != (len(raw), 8)
                    or not np.isfinite(features).all()
                ):
                    raise ValueError("returned features differ from the frozen recurrent geometry")
                hidden_sequences.append(features.copy())
            hidden = (
                np.concatenate(hidden_sequences)
                if len(hidden_sequences) > 1
                else hidden_sequences[0]
            )
            fit_rows = len(hidden)
            hidden_pin = hidden.copy()
            work = replace(work, fit_calls_attempted=1, fit_rows_attempted=fit_rows)
            fit = fit_categorical_linear(hidden, labels, 7)
            work = replace(work, fit_calls_returned=1, fit_rows_returned=fit_rows)
            guard()
            if not _same_state(hidden, hidden_pin):
                raise ValueError("readout fit changed its frozen hidden input")
            if type(fit) is not CategoricalLinearFit or fit.fit_rows != fit_rows:
                raise ValueError("readout fit returned inconsistent geometry")
            models, updates, rows = (
                list(before.readouts),
                list(before.fit_updates),
                list(before.fit_rows),
            )
            models[selected], updates[selected], rows[selected] = (
                fit,
                updates[selected] + 1,
                rows[selected] + fit_rows,
            )
            candidate = copy_snapshot(
                replace(
                    before,
                    readouts=(models[0], models[1]),
                    fit_updates=(updates[0], updates[1]),
                    fit_rows=(rows[0], rows[1]),
                )
            )
            guard()
            self._seal(candidate, guard)
            return TrainingDiagnostic(DEFINITION, fit.squared_error)
        except Exception as error:
            # Known paid prefix is retained as failed, never a repair attestation.
            self._terminal = (
                work,
                failure_baseline.completed_updates,
                failure_baseline.training_examples,
            )
            try:
                self._seal(replace(failure_baseline, failure=work))
            except Exception:
                # An unavailable capture cannot erase the permanent work latch.
                pass
            raise _failed(failure_baseline, work) from error

    def train_episode(self, episode: DemonstrationEpisode) -> TrainingDiagnostic:
        saved = copy_episode(episode)
        if saved.role != "train" or saved.num_classes != 7:
            raise ValueError("readout fitting requires a complete K7 TRAIN episode")
        return self.train_batch(*episode_arrays(saved))

    def predict(self, features: np.ndarray) -> np.ndarray:
        state = self._ready()
        raw = public._raw(features)
        selected = public._cue(raw[0])
        public._consistent_cues(raw, selected)
        model = state.readouts[selected]
        if model is None:
            raise ValueError("selected public-cue readout is not fitted")
        raw_pin = raw.copy()
        hidden = read_native_activations(state.native.heads[selected], raw)
        self._check()
        if not _same_state(state, self._expected) or not _same_state(
            (features, raw), (raw_pin, raw_pin)
        ):
            raise ValueError("readout prediction input changed")
        hidden_pin = hidden.copy()
        result = predict_categorical_linear(model, hidden)
        validate_class_probabilities(result, 7)
        if result.shape != (len(raw), 7):
            raise ValueError("readout probabilities must preserve all seven action columns")
        self._check()
        if not _same_state(state, self._expected) or not _same_state(
            (features, raw, hidden), (raw_pin, raw_pin, hidden_pin)
        ):
            raise ValueError("readout prediction input or frozen state changed")
        return result.copy()

    def start_episode(self) -> "RecurrentReadoutEpisode":
        state = self._ready()
        if any(model is None for model in state.readouts):
            raise ValueError("live readout requires both public cues fitted")
        return RecurrentReadoutEpisode(state)


class RecurrentReadoutEpisode:
    """At most16actual frames, no labels or learned updates; failure is terminal."""

    def __init__(self, state: RecurrentReadoutSnapshot) -> None:
        self._state = copy_snapshot(state)
        self._expected = deepcopy(self._state)
        self._pins = _owners(self._state)
        self._frames: tuple[tuple[float, ...], ...] = ()
        self._frames_pin: tuple[tuple[float, ...], ...] = self._frames
        self._selected: int | None = None
        self._selected_pin: int | None = None
        self._failed = False
        self._failed_pin = False
        self.feature_rows_attempted = self.feature_rows_returned = 0
        self._costs = (0, 0)

    def _check(self) -> None:
        if (
            self._failed
            or self._failed is not self._failed_pin
            or _owners(self._state) != self._pins
            or not _same_state(self._state, self._expected)
            or self._frames is not self._frames_pin
            or self._selected != self._selected_pin
            or (self.feature_rows_attempted, self.feature_rows_returned) != self._costs
        ):
            raise ValueError("live readout state/prefix changed or session already failed")

    @property
    def completed_steps(self) -> int:
        return len(self._frames)

    def snapshot_state(self) -> RecurrentReadoutSnapshot:
        self._check()
        saved = copy_snapshot(self._state)
        self._check()
        if not _same_state(saved, self._expected):
            raise ValueError("live snapshot copy changed frozen readout state")
        return saved

    def predict(self, features: np.ndarray) -> np.ndarray:
        self._check()
        raw = public._raw(features, single=True)
        if self.completed_steps >= 16:
            raise ValueError("readout session exceeds16actual frames")
        selected = public._cue(raw[0]) if self._selected is None else self._selected
        frames = self._frames + (tuple(float(x) for x in raw[0]),)
        prefix = np.array(frames, dtype=np.float64)
        prefix_pin = prefix.copy()
        public._consistent_cues(prefix, selected)
        try:
            self.feature_rows_attempted += len(prefix)
            self._costs = (self.feature_rows_attempted, self.feature_rows_returned)
            admitted_costs = self._costs
            model = self._state.readouts[selected]
            if model is None:
                raise ValueError("live readout cue is not fitted")
            hidden = read_native_activations(self._state.native.heads[selected], prefix)
            counters_unchanged = (
                self.feature_rows_attempted,
                self.feature_rows_returned,
            ) == admitted_costs
            self._costs = (admitted_costs[0], admitted_costs[1] + len(prefix))
            if counters_unchanged:
                self.feature_rows_returned = self._costs[1]
            self._check()
            if not _same_state(prefix, prefix_pin):
                raise ValueError("live readout prefix input changed")
            hidden_pin = hidden.copy()
            result = predict_categorical_linear(model, hidden[-1:])
            validate_class_probabilities(result, 7)
            if result.shape != (1, 7):
                raise ValueError("live readout requires one seven-action probability row")
            self._check()
            if not _same_state((features, prefix, hidden), (raw, prefix_pin, hidden_pin)):
                raise ValueError("live readout input changed")
            self._frames = self._frames_pin = frames
            self._selected = self._selected_pin = selected
            return result.copy()
        except Exception:
            self._failed = self._failed_pin = True
            raise
