"""Cached TRAIN event ordering with scalar fixtures only, without retrieval or scoring."""

from copy import deepcopy
import json

import pytest
from test_clm_memory_serving import _receipt

from src.app.clm_memory_serving import require_memory_serving


def test_original_receipt_uses_first_exposure_at_the_last_eligible_checkpoint() -> None:
    report, record = _receipt()
    events = record["memory_source"]["events"]
    calls = record["memory_view_report"]["calls"]
    assert [call["selection"]["items"] for call in calls] == [
        [events[24]],
        [events[25]],
        [events[14]],  # Parcel appears in B only.
        [events[26]],
        [],
    ]
    require_memory_serving(report, record)


@pytest.mark.parametrize(
    ("call_index", "substitute"),
    [
        pytest.param(0, 27, id="invoice-next-exposure"),
        pytest.param(1, 28, id="legacy-next-exposure"),
        pytest.param(2, 17, id="parcel-next-exposure"),
        pytest.param(3, 29, id="password-next-exposure"),
        pytest.param(0, 12, id="invoice-older-checkpoint"),
        pytest.param(1, 13, id="legacy-older-checkpoint"),
    ],
)
def test_matching_label_and_consistent_context_cannot_substitute_a_lower_ranked_event(
    call_index: int, substitute: int
) -> None:
    report, record = _receipt()
    calls = record["memory_view_report"]["calls"]
    selection = calls[call_index]["selection"]
    previous = selection["items"][0]["evidence"]
    event = deepcopy(record["memory_source"]["events"][substitute])
    evidence = event["evidence"]
    for key in ("policy_version", "target_id", "source_group"):
        assert evidence[key] == previous[key]
    assert evidence["request"]["query"] == previous["request"]["query"]
    if evidence["recorded_at"] == previous["recorded_at"]:
        assert evidence["evidence_id"] > previous["evidence_id"]
    else:
        assert evidence["recorded_at"] < previous["recorded_at"]

    # Replace both saved projections, keeping the untouched sealed TRAIN stores.
    selection["items"] = [event]
    context = json.loads(selection["context"])
    summary = context["decision_evidence"][0]
    for key in ("evidence_id", "observed_at", "available_at", "recorded_at"):
        summary[key] = evidence[key]
    selection["context"] = json.dumps(context, separators=(",", ":"))
    # Earlier checkpoint names are shorter. Account for the exact byte delta
    # through the fallback so an unrelated work mismatch cannot reject the case.
    size = len(selection["context"].encode("utf-8"))
    delta = size - selection["work"]["rendered_bytes"]
    selection["work"]["rendered_bytes"] = size
    for entry in calls[call_index:]:
        entry["store_work_after"]["rendered_bytes"] += delta

    with pytest.raises(ValueError):
        require_memory_serving(report, record)
