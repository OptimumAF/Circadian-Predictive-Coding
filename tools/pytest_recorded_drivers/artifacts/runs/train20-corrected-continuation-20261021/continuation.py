"""Bounded artifact-local continuation of released TRAIN20 demonstrations.

Use existing head-GN and actor/shadow ports. Qualified raw/model binding remains
with the caller; this helper neither qualifies data nor collects, predicts,
initializes, fits, promotes, restores budgets or retries failed work.
"""

from copy import deepcopy
from dataclasses import asdict
import json
import math
from time import monotonic
from typing import Any, cast

import numpy as np

from src.adapters.continuous_head_learnability import (
    RecordedContinuousHead,
    _native_work,
    head_protocol,
)
from src.adapters.continuous_learnability_demo import ContinuousLearnabilityResult
from src.adapters.continuous_learnability_modes import same_continuous_state
from src.adapters.numpy_continuous_bc import NumpyContinuousBCLearner, _snapshot
from src.app.actor_shadow import ActorShadowRuntime
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.core.continuous_bc import OBJECTIVE
from src.core.continuous_demonstration import ContinuousEpisode, continuous_training_pairs
from src.core.experience import Experience, ExperiencePermissions, LabelArrival, LogicalClock
from src.core.pick_cube_action_history import validate_action_history_training_episode
from src.core.pick_cube_taskspace_history import PickCubeTaskSpaceHistoryRecipe
from src.core.pick_cube_train_context import pick_cube_training_context


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _require_owner(owner, expected, state_owner=None, *, observe=False):
    if type(owner) is not NumpyContinuousBCLearner:
        raise RuntimeError("continuation native BP owner changed")
    before, policy = owner._state, owner._policy
    if state_owner is not None and before is not state_owner:
        raise RuntimeError("continuation native state owner changed")
    if not same_continuous_state(expected, _snapshot(before, policy)):
        raise RuntimeError("continuation native state changed")
    if observe and not same_continuous_state(expected, owner.snapshot_state()):
        raise RuntimeError("continuation public/native snapshot differs")
    if (
        owner._state is not before
        or owner._policy is not policy
        or not same_continuous_state(expected, _snapshot(owner._state, owner._policy))
    ):
        raise RuntimeError("continuation owner changed during observation")


def continue_training(source, model_episode, *, updates=8):
    """Release only a detached successful continuation; retain all paid failures.

    One-to-eight updates and one-to-fifty rows bound correctness fixtures. The
    frozen real study independently binds eight updates and its original15 rows.
    New exposure clocks1000+2i/1001+2i do not overwrite original teacher metadata.
    """
    if type(updates) is not int or not 1 <= updates <= 8:
        raise ValueError("continuation updates must be a native integer in1..8")
    if type(source) is not NumpyContinuousBCLearner:
        raise ValueError("continuation requires an exact native BP learner")
    source_state, source_policy = source._state, source._policy
    initial = _snapshot(source_state, source_policy)
    policy = initial.policy
    if (
        policy.training_role != "train"
        or policy.binary_gripper_axis is not None
        or policy.spec.observation_dim != 12
        or not 1 <= policy.hidden_dim <= 64
        or len(policy.spec.action_units) != 4
        or policy.observation_standardization is not None
    ):
        raise ValueError("continuation requires TRAIN common-MSE BP with identity TS12 and H<=64")
    if (
        type(model_episode) is not ContinuousEpisode
        or model_episode.role != "train"
        or model_episode.episode_id != "pick-cube-observed-grasp-teacher-20"
        or model_episode.context != pick_cube_training_context(20)
        or model_episode.spec != policy.spec
        or not 1 <= len(model_episode.transitions) <= 50
    ):
        raise ValueError("continuation requires the declared encoded TRAIN20 episode")
    recipe = PickCubeTaskSpaceHistoryRecipe(mode="executed")
    episode = validate_action_history_training_episode(model_episode, recipe)
    original_episode_seal, episode_seal = _json(asdict(model_episode)), _json(asdict(episode))
    rows = len(episode.transitions)
    x, y = continuous_training_pairs(episode)
    features, targets = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    owned_features, owned_targets = features.copy(), targets.copy()
    _require_owner(source, initial, source_state, observe=True)
    started = monotonic()
    native: list[dict[str, Any]] = []
    facade = RecordedContinuousHead(source, native, updates)
    clock = LogicalClock()
    clock.advance_to(1000)
    limits = ToyExecutionBudget(max_training_updates=updates)
    budget = ToyBudgetSession(limits, monotonic)
    born = (budget.budget, budget.clock, budget.started_at, budget.progress)
    limit_seal, last_wall = _json(asdict(limits)), budget.last_clock
    _require_owner(source, initial, source_state)
    runtime = ActorShadowRuntime(
        facade,
        actor_version="actor-0",
        candidate_version="candidate-0",
        clock=clock,
        budget=budget,
        max_experiences=updates,
        max_consolidations=0,
    )
    actor, inbox = runtime._actor, runtime._inbox
    candidateport = cast(RecordedContinuousHead, runtime._candidate)
    actorport = cast(RecordedContinuousHead, actor._learner)
    raw_actor, raw_candidate = actorport._learner, candidateport._learner
    actor_state, admitted_state = raw_actor._state, raw_candidate._state
    actor_policy, candidate_policy = raw_actor._policy, raw_candidate._policy
    admitted, committed, attempts, tick = initial, 0, 0, 1000
    receipt_objects: tuple[Any, ...] = ()
    receipt_prefix: list[dict[str, Any]] = []
    native_prefix: list[dict[str, Any]] = []
    owners = (
        runtime._actor,
        runtime._candidate,
        runtime._inbox,
        actor._learner,
        actorport._learner,
        candidateport._learner,
        runtime._attempted_ids,
        runtime._consolidations,
        inbox._applied,
        inbox._experiences,
        inbox._labels,
        inbox._event_ids,
    )
    report: dict[str, Any] = dict(
        protocol="train20_head_continuation_v1",
        complete=False,
        head_gauss_newton=head_protocol(),
        recipe=asdict(recipe),
        budget=asdict(limits),
        initial_counts=dict(
            updates=initial.completed_updates, training_rows=initial.training_examples
        ),
        final_counts=None,
        original_episode=dict(
            episode_id=episode.episode_id, context=episode.context, role=episode.role, rows=rows
        ),
        derived_exposure_clocks=dict(
            observed_start=1000,
            arrived_start=1001,
            stride=2,
            scope="new released exposure clocks; original teacher metadata unchanged",
        ),
        events=[],
        source_exact=False,
        actor_exact=False,
    )
    metadata = _json(
        {
            k: report[k]
            for k in (
                "protocol",
                "head_gauss_newton",
                "recipe",
                "budget",
                "initial_counts",
                "original_episode",
                "derived_exposure_clocks",
            )
        }
    )
    event_items = report["events"]
    event_seals: list[tuple[Any, str]] = []
    capture_seal = None
    detached: NumpyContinuousBCLearner | None = None
    detached_pin: tuple[NumpyContinuousBCLearner, Any, Any] | None = None
    paid_keys = (
        "native_updates",
        "sealed_native_updates",
        "validated_native_updates",
        "applied_updates",
        "sealed_applied_updates",
        "progress",
        "update_attempts",
        "attempted_training_rows",
    )

    def capture():
        nonlocal capture_seal
        previous = {k: report.get(k) for k in paid_keys}
        changed = capture_seal is not None and _json(previous) != capture_seal
        if changed:
            report.setdefault("corrupted_copied_evidence", deepcopy(previous))
        report.update(
            native_updates=deepcopy(native),
            sealed_native_updates=[json.loads(payload) for _, payload in facade._records],
            validated_native_updates=deepcopy(native_prefix),
            applied_updates=[asdict(v) for v in inbox._applied.values()],
            sealed_applied_updates=deepcopy(receipt_prefix),
            progress=dict(
                updates_completed=budget.updates_completed,
                replay_examples_completed=budget.replay_examples_completed,
                logical_tick=clock._time,
            ),
            update_attempts=attempts,
            attempted_training_rows=attempts * rows,
            unreturned_training_work_unknown=attempts > len(native),
        )
        capture_seal = _json({k: report[k] for k in paid_keys})
        if changed:
            raise RuntimeError("preceding copied paid continuation evidence changed")

    def require(*, observe=False):
        nonlocal last_wall
        current_owners = (
            runtime._actor,
            runtime._candidate,
            runtime._inbox,
            actor._learner,
            actorport._learner,
            candidateport._learner,
            runtime._attempted_ids,
            runtime._consolidations,
            inbox._applied,
            inbox._experiences,
            inbox._labels,
            inbox._event_ids,
        )
        if any(a is not b for a, b in zip(owners, current_owners, strict=True)):
            raise RuntimeError("continuation runtime owner was replaced")
        if (
            source._policy is not source_policy
            or raw_actor._policy is not actor_policy
            or raw_candidate._policy is not candidate_policy
            or budget.budget is not born[0]
            or budget.clock is not born[1]
            or budget.progress is not born[3]
            or type(budget.started_at) is not float
            or budget.started_at != born[2]
            or _json(asdict(limits)) != limit_seal
            or runtime._budget is not budget
            or inbox._budget is not budget
            or inbox._clock is not clock
            or inbox._learner is not candidateport
            or type(clock._time) is not int
            or clock._time != tick
            or type(budget.updates_completed) is not int
            or budget.updates_completed != committed
            or type(budget.replay_examples_completed) is not int
            or budget.replay_examples_completed != 0
            or type(budget.last_clock) is not float
            or not math.isfinite(budget.last_clock)
            or budget.last_clock < last_wall
            or runtime._consolidation_limit != 0
            or runtime._attempted_ids
            or runtime._consolidations
            or runtime._stopped is not False
            or runtime._retired is not False
            or inbox._stopped is not False
            or runtime._candidate_version != "candidate-0"
            or inbox._learner_version != "candidate-0"
            or actor._version != "actor-0"
            or runtime._training_role != "train"
            or inbox._training_role != "train"
            or type(inbox._capacity) is not int
            or inbox._capacity != updates
        ):
            raise RuntimeError("original continuation budget/clock/authority changed")
        last_wall = budget.last_clock
        for port in (facade, actorport, candidateport):
            port.require_reports(native)
        candidateport.require_latest(admitted)
        _require_owner(source, initial, source_state, observe=observe)
        _require_owner(raw_actor, initial, actor_state, observe=observe)
        _require_owner(raw_candidate, admitted, admitted_state, observe=observe)
        current = tuple(inbox._applied.values())
        if (
            len(current) != len(receipt_objects)
            or any(a is not b for a, b in zip(current, receipt_objects, strict=True))
            or _json([asdict(v) for v in current]) != _json(receipt_prefix)
            or _json(native) != _json(native_prefix)
        ):
            raise RuntimeError("preceding native/receipt continuation evidence changed")
        if (
            report["events"] is not event_items
            or len(event_items) != len(event_seals)
            or any(
                event_items[i] is not obj or _json(obj) != payload
                for i, (obj, payload) in enumerate(event_seals)
            )
        ):
            raise RuntimeError("original continuation event prefix changed")
        if (
            capture_seal is not None
            and _json({k: report.get(k) for k in paid_keys}) != capture_seal
        ):
            raise RuntimeError("copied paid evidence changed")
        if (
            model_episode.spec != policy.spec
            or _json(asdict(model_episode)) != original_episode_seal
            or _json(asdict(episode)) != episode_seal
            or not np.array_equal(features, owned_features)
            or not np.array_equal(targets, owned_targets)
            or metadata
            != _json(
                {
                    k: report[k]
                    for k in (
                        "protocol",
                        "head_gauss_newton",
                        "recipe",
                        "budget",
                        "initial_counts",
                        "original_episode",
                        "derived_exposure_clocks",
                    )
                }
            )
        ):
            raise RuntimeError("original TRAIN20 input or continuation metadata changed")
        for i, event in enumerate(inbox._experiences.values()):
            if (
                event.sample_id != f"train20-{i}"
                or event.episode_id != episode.episode_id
                or event.observed_at != 1000 + 2 * i
                or event.role != "train"
                or event.model_version != "actor-0"
                or event.permissions != ExperiencePermissions(training=True)
                or not np.array_equal(event.features, owned_features)
            ):
                raise RuntimeError("retained continuation TRAIN exposure changed")
        for i, label in enumerate(inbox._labels.values()):
            if (
                label.sample_id != f"train20-{i}"
                or label.event_id != f"train20-label-{i}"
                or label.episode_id != episode.episode_id
                or label.arrived_at != 1001 + 2 * i
                or label.role != "train"
                or label.model_version != "actor-0"
                or not np.array_equal(label.targets, owned_targets)
            ):
                raise RuntimeError("retained continuation TRAIN target changed")

    def stable():
        require(observe=True)
        # A later public snapshot may alter an earlier native owner: close purely.
        require()

    def require_detached(*, observe=False):
        if (
            detached_pin is None
            or detached is not detached_pin[0]
            or detached._policy is not detached_pin[2]
        ):
            raise RuntimeError("detached continuation owner or policy changed")
        _require_owner(detached, admitted, detached_pin[1], observe=observe)

    def observer(stage, read_origin):
        nonlocal admitted, admitted_state, committed, receipt_objects, receipt_prefix, native_prefix
        if stage == "started":
            # This hook runs after the original budget observer, before native math.
            require()
            origin = read_origin()
            if (
                origin.learner is not candidateport
                or not np.array_equal(origin.features, owned_features)
                or not np.array_equal(origin.targets, owned_targets)
            ):
                raise RuntimeError("actual native input/owner differs")
        elif stage == "completed":
            observed = _snapshot(raw_candidate._state, raw_candidate._policy)
            current = tuple(inbox._applied.values())
            capture()  # Returned-native work and receipt are paid even if checks fail.
            candidateport.require_reports(native)
            candidateport.require_latest(observed)
            if (
                len(current) != committed + 1
                or len(native) != committed + 1
                or any(a is not b for a, b in zip(current[:-1], receipt_objects, strict=True))
                or _json(native[:-1]) != _json(native_prefix)
                or _json([asdict(v) for v in current[:-1]]) != _json(receipt_prefix)
            ):
                raise RuntimeError("native publication replaced preceding evidence")
            receipt = current[-1]
            i = committed
            if (
                receipt.sample_id != f"train20-{i}"
                or receipt.event_id != f"train20-label-{i}"
                or receipt.episode_id != episode.episode_id
                or (receipt.observed_at, receipt.arrived_at, receipt.applied_at)
                != (1000 + 2 * i, 1001 + 2 * i, 1001 + 2 * i)
                or receipt.update_number != i + 1
                or receipt.actor_version != "actor-0"
                or receipt.learner_version != "candidate-0"
                or receipt.diagnostic.definition != OBJECTIVE
                or asdict(receipt.diagnostic) != native[-1]["diagnostic"]
                or native[-1]["training_rows"] != rows
                or observed.policy != policy
                or (observed.completed_updates, observed.training_examples)
                != (initial.completed_updates + i + 1, initial.training_examples + (i + 1) * rows)
            ):
                raise RuntimeError("continuation returned receipt/state differs")
            admitted, admitted_state, committed = observed, raw_candidate._state, i + 1
            receipt_objects, receipt_prefix = current, [asdict(v) for v in current]
            native_prefix = deepcopy(native)
            capture()
            require()

    detached = None
    try:
        capture()
        stable()
        for i in range(updates):
            tick = 1000 + 2 * i
            clock.advance_to(tick)
            capture()
            stable()
            event = dict(
                index=i,
                observed_at=tick,
                arrived_at=tick + 1,
                deferred_exact=False,
                update_attempted=False,
                success_validated=False,
            )
            event_items.append(event)
            event_seals.append((event, _json(event)))
            runtime.record_experience(
                Experience(
                    f"train20-{i}",
                    episode.episode_id,
                    tick,
                    "actor-0",
                    features,
                    "train",
                    ExperiencePermissions(training=True),
                )
            )
            stable()
            if runtime.train_ready(max_updates=1) != ():
                raise RuntimeError("unarrived labels admitted native work")
            stable()
            event["deferred_exact"] = True
            event_seals[-1] = (event, _json(event))
            tick += 1
            clock.advance_to(tick)
            capture()
            runtime.record_label(
                LabelArrival(
                    f"train20-label-{i}",
                    f"train20-{i}",
                    episode.episode_id,
                    tick,
                    "actor-0",
                    targets,
                    "train",
                )
            )
            stable()
            attempts += 1
            event["update_attempted"] = True
            event_seals[-1] = (event, _json(event))
            try:
                returned = runtime.train_ready(max_updates=1, native_observer=observer)
            finally:
                capture()
            if len(returned) != 1 or returned[0] is not receipt_objects[-1]:
                raise RuntimeError("original returned receipt differs")
            event["success_validated"] = True
            event_seals[-1] = (event, _json(event))
            stable()
        if runtime.train_ready(max_updates=1) != ():
            raise RuntimeError("continuation has unexpected remaining work")
        stable()
        detached = source.fork()
        if type(detached) is not NumpyContinuousBCLearner or any(
            detached is v for v in (source, raw_actor, raw_candidate)
        ):
            raise RuntimeError("detached continuation aliases a live owner")
        detached.restore_state(admitted)
        detached_pin = (detached, detached._state, detached._policy)
        require_detached(observe=True)
        stable()
        counts, flags, weights = _native_work(native)
        report["work"] = dict(
            optimizer_updates=committed,
            head_gauss_newton_updates=committed,
            training_rows=committed * rows,
            native_update_counts=counts,
            native_work_flags=flags,
            native_event_row_weights=weights,
            initializations=0,
            fits=0,
            sgd_updates=0,
            prediction_calls=0,
            solver_work_known=False,
            named_model_owners=4,
            retained_native_records=len(native),
            latest_native_model_pins=1,
            inbox_feature_target_numeric_bytes=committed * rows * 16 * 8,
            parameter_momentum_numeric_bytes_per_owner=16
            * (12 * policy.hidden_dim + policy.hidden_dim + 4 * policy.hidden_dim + 4),
            scope="selected native work; solver workspace/arithmetic, validation, copies and Python/RSS additional",
        )
        report["final_counts"] = dict(
            updates=admitted.completed_updates, training_rows=admitted.training_examples
        )
        work_seal = _json((report["work"], report["final_counts"]))
        report["elapsed_seconds"] = monotonic() - started
        stable()
        require_detached(observe=True)
        require()
        require_detached()
        if _json((report["work"], report["final_counts"])) != work_seal:
            raise RuntimeError("final continuation work changed")
        report.update(source_exact=True, actor_exact=True, complete=True)
    except Exception as error:
        report.update(complete=False, error=f"{type(error).__name__}: {error}")
        if hasattr(error, "work"):
            report["failed_native_work"] = deepcopy(error.work)
        detached = None
    finally:
        try:
            capture()
        except Exception as error:
            report.update(complete=False, capture_error=f"{type(error).__name__}: {error}")
            detached = None
        if "elapsed_seconds" not in report:
            report["elapsed_seconds"] = monotonic() - started
        if report["complete"]:
            try:
                require()
                require_detached()
            except Exception as error:
                report.update(complete=False, final_error=f"{type(error).__name__}: {error}")
                detached = None
    return ContinuousLearnabilityResult(report, detached if report["complete"] else None)
