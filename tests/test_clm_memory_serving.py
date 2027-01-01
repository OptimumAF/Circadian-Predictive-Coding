"""Cached fallback admission using fixed scalar receipts, without a learner or backend."""

from copy import deepcopy
from dataclasses import asdict
import json
from unittest import TestCase

from src.app.clm_memory_serving import memory_serving_requests, require_memory_serving
from src.core.temporal_decision_sequence import CHECKPOINTS, temporal_examples


def _wire(value):
    return json.loads(json.dumps(value))


def _receipt():
    """Build just the source, copy and five calls consumed by this admission port."""
    permissions = dict(training=True, replay=True, evaluation=False)
    events = []
    for count, phase in CHECKPOINTS[1:]:
        for exposure in range(4):
            observed = 2 * (count - 4 + exposure)
            for example in temporal_examples(phase, "train", exposure=exposure):
                events.append(
                    dict(
                        revision=0,
                        evidence=dict(
                            evidence_id=example.request.request_id,
                            observed_at=observed,
                            available_at=observed + 1,
                            recorded_at=2 * count - 1,
                            policy_version=example.policy_version,
                            source_group=example.source_group,
                            request=asdict(example.request),
                            target_id=example.target_id,
                            role="train",
                            permissions=permissions.copy(),
                        ),
                    )
                )

    storage = len(json.dumps(events, separators=(",", ":")).encode())
    source = dict(
        complete=True,
        events=events,
        storage_bytes=storage,
        permissions=permissions,
        work=dict(
            writes_attempted=36,
            writes_completed=36,
            retrieval_attempts=16,
            retrievals_completed=16,
            metadata_scans=288,
            candidate_comparisons=192,
            token_visits=224,
            rendered_bytes=2335,
        ),
    )
    writes = dict(
        writes_attempted=36,
        writes_completed=36,
        retrieval_attempts=0,
        retrievals_completed=0,
        metadata_scans=0,
        candidate_comparisons=0,
        token_visits=0,
        rendered_bytes=0,
    )
    calls = []
    totals = writes.copy()
    # Earliest ID at the last checkpoint for each known query. Parcel arrived in B.
    for request, position in zip(memory_serving_requests(), (24, 25, 14, 26, None), strict=True):
        selected = []
        summaries = []
        if position is not None:
            event = _wire(events[position])
            selected.append(event)
            row = event["evidence"]
            summaries.append(
                dict(
                    evidence_id=row["evidence_id"],
                    revision=0,
                    query=row["request"]["query"],
                    target_id=row["target_id"],
                    observed_at=row["observed_at"],
                    available_at=row["available_at"],
                    recorded_at=row["recorded_at"],
                    policy_version=row["policy_version"],
                    source_group=row["source_group"],
                )
            )
        context = json.dumps(dict(decision_evidence=summaries), separators=(",", ":"))
        target = selected[0]["evidence"]["target_id"] if selected else "defer"
        work = dict(
            metadata_scans=36,
            candidate_comparisons=24,
            token_visits=26 if selected else 27,
            rendered_bytes=len(context.encode()),
        )
        for name, count in work.items():
            totals[name] += count
        totals["retrieval_attempts"] += 1
        totals["retrievals_completed"] += 1
        query = _wire(asdict(request))
        result = dict(
            request_id=request.request_id,
            selected_id=target,
            probabilities=[
                [c.candidate_id, float(c.candidate_id == target)]
                for c in request.allowed_candidates
            ],
        )
        calls.append(
            dict(
                request=query,
                result=result,
                choice_source="memory" if selected else "fallback",
                supplied=query if not selected else None,
                store_work_after=totals.copy(),
                selection=dict(items=selected, context=context, work=work),
            )
        )

    record = dict(
        memory_source=_wire(source),
        unscored_request_ids=["typed-after-return-unseen"],
        predictions=[deepcopy(call["result"]) for call in calls],
        memory_binding_work=dict(
            binding_attempts=1,
            binding_returns=1,
            copy_write_attempts=36,
            copy_write_returns=36,
            source_events=36,
            source_storage_bytes=storage,
            view_storage_bytes=storage,
            source_work=deepcopy(source["work"]),
            cutoff=23,
            policy_version="v2",
            max_calls=5,
            copy_return_unknown=False,
            view_write_work=writes,
        ),
        memory_view_report=dict(
            mode="fallback",
            cutoff=23,
            policy_version="v2",
            calls=calls,
            work=dict(
                attempted=5, returned=5, validated=5, callback_attempted=1, callback_returned=1
            ),
        ),
    )
    return dict(training_replay_consent=True, train_evidence_memory=source), record


class TestMemoryServing(TestCase):
    def test_live_tuple_source_and_serialized_report_are_both_read_only(self):
        report, record = _receipt()
        for original in (report, _wire(report)):
            before = deepcopy((original, record))
            require_memory_serving(original, record)
            self.assertEqual(before, (original, record))

    def test_selected_consent_must_be_boolean_even_when_context_omits_it(self):
        for flag, alias in (("training", 1), ("replay", 1), ("evaluation", 0), ("replay", 1.0)):
            with self.subTest(flag=flag, alias=alias):
                report, record = _receipt()
                selection = record["memory_view_report"]["calls"][0]["selection"]
                selection["items"][0]["evidence"]["permissions"][flag] = alias
                with self.assertRaises(ValueError):
                    require_memory_serving(report, record)

    def test_reordered_keys_are_harmless_but_changing_the_request_shape_is_not(self):
        report, record = _receipt()
        item = record["memory_view_report"]["calls"][1]["selection"]["items"][0]
        item["evidence"] = dict(reversed(item["evidence"].items()))
        require_memory_serving(report, record)
        request = item["evidence"]["request"]
        request["allowed_candidates"] = tuple(request["allowed_candidates"])
        with self.assertRaises(ValueError):
            require_memory_serving(report, record)

    def test_owner_consent_and_agreeing_copies_cannot_authorize_numeric_flags(self):
        for marker in (False, 1, 1.0, None):
            with self.subTest(marker=marker):
                report, record = _receipt()
                report["training_replay_consent"] = marker
                with self.assertRaises(ValueError):
                    require_memory_serving(report, record)
        for replay in (False, 1, 1.0, None):
            with self.subTest(replay=replay):
                report, record = _receipt()
                for source in (report["train_evidence_memory"], record["memory_source"]):
                    source["permissions"]["replay"] = replay
                with self.assertRaises(ValueError):
                    require_memory_serving(report, record)

    def test_source_copy_and_coordinated_changes_cannot_replace_a_canonical_event(self):
        for location in ("original", "copy", "both"):
            for key, value in (
                ("permissions", dict(training=True, replay=1, evaluation=False)),
                ("observed_at", False),
                ("available_at", 1.0),
            ):
                with self.subTest(location=location, key=key):
                    report, record = _receipt()
                    if location != "copy":
                        report["train_evidence_memory"]["events"][0]["evidence"][key] = value
                    if location != "original":
                        record["memory_source"]["events"][0]["evidence"][key] = value
                    with self.assertRaises(ValueError):
                        require_memory_serving(report, record)
