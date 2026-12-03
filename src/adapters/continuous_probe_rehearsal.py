"""Bound TRAIN rehearsal and current-only row repetition for private probes.

Owns complete TRAIN sources, fixed optional row indices and the original replay
exposure budget. Reserved inputs remain separately bound. No role conversion,
retention of probe rows, model selection, runtime, IO or promotion belongs here.
"""

from copy import deepcopy
from dataclasses import asdict

import numpy as np

from src.adapters.continuous_probe_fit import _FullProbeBinding
from src.adapters.numpy_continuous_bc import NumpyContinuousBCLearner
from src.app.continuous_stream_rehearsal import (
    _BudgetBinding,
    _own_replay_bank,
    _signature,
    prepare_replay_bank,
)
from src.app.toy_execution_budget import ToyBudgetSession
from src.core.continuous_demonstration import continuous_training_pairs


def _first_order_batch_options(plan, episodes, budget, row_indices, repeat_indices):
    replay = plan is not None or episodes != () or budget is not None or row_indices is not None
    if replay and (plan is None or budget is None or not episodes or repeat_indices is not None):
        raise ValueError(
            "first-order return needs complete old TRAIN packet replay authority or current repeats"
        )
    if replay:
        return dict(
            first_order_batch=True,
            replay_plan=plan,
            replay_episodes=episodes,
            replay_budget=budget,
            replay_row_indices=row_indices,
        )
    if repeat_indices is not None:
        return dict(first_order_batch=True, current_repeat_indices=repeat_indices)
    return {}


def _require_probe_packet(features, targets, expected_features, expected_targets):
    for actual, expected in ((features, expected_features), (targets, expected_targets)):
        if (
            type(actual) is not np.ndarray
            or actual.dtype != np.float64
            or actual.shape != (len(expected), len(expected[0]))
            or not np.array_equal(actual, expected)
        ):
            raise ValueError("joint probe wake arrays differ from reserved packet")


def _own_row_indices(selection, bank):
    if type(selection) is not tuple or len(selection) != len(bank):
        raise ValueError(
            "indexed replay requires an exact tuple of row indices for each TRAIN source"
        )
    for indices, source in zip(selection, bank, strict=True):
        if (
            type(indices) is not tuple
            or not 1 <= len(indices) <= len(source.transitions)
            or any(type(i) is not int or not 0 <= i < len(source.transitions) for i in indices)
            or any(left >= right for left, right in zip(indices, indices[1:]))
        ):
            raise ValueError("indexed replay needs nonempty strictly increasing TRAIN row indices")
    return selection


class _ProbeRehearsalBinding:
    def __init__(
        self,
        training,
        evaluation,
        plan,
        episodes,
        budget,
        readouts,
        *,
        row_indices: tuple[tuple[int, ...], ...] | None = None,
    ):
        own_bank = prepare_replay_bank if row_indices is None else _own_replay_bank
        self.plan, self.bank, self.retained_rows, self.numeric_bytes = own_bank(plan, episodes)
        self.row_indices = None if row_indices is None else _own_row_indices(row_indices, self.bank)
        self.rows = (
            self.retained_rows
            if self.row_indices is None
            else sum(len(indices) for indices in self.row_indices)
        )
        if self.rows > self.plan.max_replay_examples:
            raise ValueError("selected TRAIN rows must fit one replay exposure allowance")
        if self.plan.every_updates != 1:
            raise ValueError("joint probe rehearsal requires every_updates=1")
        if any(
            item.spec != training.spec
            or item.episode_id in (training.episode_id, evaluation.episode_id)
            or item not in readouts
            for item in self.bank
        ):
            raise ValueError("replay requires separately supplied original old TRAIN readouts")
        if (
            type(budget) is not ToyBudgetSession
            or budget.budget.max_replay_examples != self.plan.max_replay_examples
            or budget.updates_completed != 0
            or budget.replay_examples_completed != 0
        ):
            raise ValueError("probe rehearsal requires a fresh original separate replay budget")
        self._budget = _BudgetBinding(budget)
        new = _FullProbeBinding.from_training(training)
        self.training_id = training.episode_id
        self.features, self.targets = new.features, new.targets
        old = [continuous_training_pairs(item, role="train") for item in self.bank]
        if self.row_indices is not None:
            # Keep complete episodes as authority. A packet uses original rows
            # and never rebuilds trajectory joins or action history.
            old = [
                (tuple(inputs[i] for i in indices), tuple(targets[i] for i in indices))
                for (inputs, targets), indices in zip(old, self.row_indices, strict=True)
            ]
        self._joint = _FullProbeBinding(
            self.features + tuple(tuple(row) for inputs, _ in old for row in inputs),
            self.targets + tuple(tuple(row) for _, targets in old for row in targets),
        )
        self.training_rows = len(self._joint.features)
        self._report_header = deepcopy(self._metadata())
        self._birth = self._configuration()
        self.charged = self.attempts = self.returns = 0
        self.failed = False
        self.require()

    def _configuration(self):
        return (
            id(self.plan),
            id(self.bank),
            id(self.row_indices),
            id(self.features),
            id(self.targets),
            id(self._joint),
            id(self._budget),
            self.rows,
            self.retained_rows,
            self.numeric_bytes,
            self.training_rows,
            self.training_id,
            _signature(
                (self.plan, self.bank, self.row_indices, self.features, self.targets, self._joint)
            ),
        )

    def require(self):
        if self.failed or self._configuration() != self._birth:
            raise RuntimeError("probe rehearsal stopped or original inputs changed")
        self._budget.check(0, self.charged)

    def check_boundary(self):
        try:
            self.require()
            self._budget.session.before_final()
            self.require()
        except BaseException:
            self.failed = True
            raise

    def update(self, learner, features, targets):
        if type(learner) is not NumpyContinuousBCLearner:
            raise ValueError("joint full-network probe requires exact BP")
        return self.first_order_update(
            lambda x, y: self._joint.update(learner, x, y), features, targets
        )

    def first_order_update(self, train, features, targets):
        self.require()
        _require_probe_packet(features, targets, self.features, self.targets)
        # One native joint update uses two separately authorized roles.
        # Charge old TRAIN exposure before any kernel, even on failure.
        try:
            self._budget.session.before_sleep()
            self.require()
            remaining = self._budget.session.remaining_replay_examples
            if type(remaining) is not int or remaining < self.rows:
                self._budget.session.stop_replay()
            previous = self.charged
            try:
                self._budget.session.record_replay(self.rows)
            finally:
                observed = self._budget.session.replay_examples_completed
                if type(observed) is int and observed >= previous:
                    self.charged = observed
            if self.charged != previous + self.rows:
                raise RuntimeError("joint probe replay charge differs from original budget")
            self.require()
            x = np.asarray(self._joint.features, dtype=np.float64)
            y = np.asarray(self._joint.targets, dtype=np.float64)
            self.attempts += 1
            result = train(x, y)
            self.returns += 1
            # The existing recorded port must save this paid result BEFORE any
            # post-native observer can refuse it. The outer boundary checks next.
            return result
        except BaseException:
            self.failed = True
            raise

    def _metadata(self):
        offset = len(self.features)
        spans = [dict(role="probe_train", episode_id=self.training_id, start=0, stop=offset)]
        for position, item in enumerate(self.bank):
            indices = None if self.row_indices is None else self.row_indices[position]
            stop = offset + (len(item.transitions) if indices is None else len(indices))
            span = dict(role="train", episode_id=item.episode_id, start=offset, stop=stop)
            if indices is not None:
                span["source_row_indices"] = list(indices)
            spans.append(span)
            offset = stop
        report = dict(
            mode="joint_old_train",
            plan=asdict(self.plan),
            bank_episode_ids=[e.episode_id for e in self.bank],
            bank_rows=self.retained_rows,
            retained_numeric_bytes=self.numeric_bytes,
            joint_training_rows=self.training_rows,
            row_spans=spans,
            joint_array_numeric_bytes_per_fit=8
            * self.training_rows
            * (len(self.features[0]) + len(self.targets[0])),
            original_limits=self._budget.limit_report,
            scope="Old TRAIN bank only; probe_train rows are transient. Joint fits add rows/compute, not extra wake updates. Payload excludes containers/copies/RSS; native work is in native_updates. Charges include failed attempts, not just commits.",
        )
        if self.row_indices is not None:
            report.update(mode="joint_old_train_indexed", replay_rows_per_fit=self.rows)
        return report

    def report(self):
        # Preserve admitted metadata even when a later callback corrupts live inputs.
        result = deepcopy(self._report_header)
        observed = self._budget.session.replay_examples_completed
        result.update(
            charged_exposures=self.charged,
            native_attempts=self.attempts,
            native_returns=self.returns,
            stopped=self.failed,
            observed_budget_exposures=observed if type(observed) is int else None,
            charge_count_unknown=type(observed) is not int or observed != self.charged,
            unreturned_native_work_unknown=self.attempts != self.returns,
        )
        return result


class _ProbeRepeatBinding:
    """Repeat fixed rows of the exact released probe_train packet at each wake."""

    def __init__(self, training, indices):
        if (
            type(indices) is not tuple
            or not 1 <= len(indices) <= len(training.transitions)
            or any(type(i) is not int or not 0 <= i < len(training.transitions) for i in indices)
            or any(left >= right for left, right in zip(indices, indices[1:]))
        ):
            raise ValueError("current repeats need nonempty strictly increasing probe row indices")
        self.indices = indices
        self.packet = _FullProbeBinding.from_training(training)
        self.training_rows = len(self.packet.features) + len(indices)
        self._header = dict(
            mode="current_probe_repeat",
            role="probe_train",
            episode_id=training.episode_id,
            source_row_indices=list(indices),
            repeated_rows_per_update=len(indices),
            joint_training_rows=self.training_rows,
        )
        self._birth = self._configuration()
        self.attempts = self.returns = 0
        self.failed = False

    def _configuration(self):
        return (
            id(self.packet),
            id(self.indices),
            self.training_rows,
            _signature((self.packet, self.indices)),
        )

    def check_boundary(self):
        if self.failed or self._configuration() != self._birth:
            self.failed = True
            raise RuntimeError("current repetition stopped or original packet changed")

    def first_order_update(self, train, features, targets):
        self.check_boundary()
        _require_probe_packet(features, targets, self.packet.features, self.packet.targets)
        try:
            x = np.asarray(
                self.packet.features + tuple(self.packet.features[i] for i in self.indices),
                dtype=np.float64,
            )
            y = np.asarray(
                self.packet.targets + tuple(self.packet.targets[i] for i in self.indices),
                dtype=np.float64,
            )
            self.attempts += 1
            result = train(x, y)
            self.returns += 1
            return result
        except BaseException:
            self.failed = True
            raise

    def report(self):
        return dict(
            deepcopy(self._header),
            native_attempts=self.attempts,
            native_returns=self.returns,
            repeated_exposures_attempted=self.attempts * self._header["repeated_rows_per_update"],
            stopped=self.failed,
        )
