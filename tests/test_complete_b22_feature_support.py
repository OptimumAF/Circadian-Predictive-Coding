"""Stored TRAIN support uses only features and keeps source episodes separate."""

from dataclasses import replace

import pytest

from scripts import push_cube_training_readouts as readouts
from src.core.continuous_demonstration import ContinuousEpisode
from test_complete_b22_neural import groups


def _fixed_geometry():
    results: list[tuple[str, ContinuousEpisode]] = []
    for index, (name, episode) in enumerate(groups()):
        observation = (float(name == "b22"), float(index)) + (0.0,) * 10
        rows = tuple(
            replace(row, observation=observation, next_observation=observation)
            for row in episode.transitions
        )
        results.append((name, replace(episode, transitions=rows)))
    return tuple(results)


def test_should_compare_fixed_banks_without_same_episode_or_cross_grasp_matches():
    given = _fixed_geometry()
    report = readouts.summarize_complete_b22_feature_support(given)

    assert report["rehearsal_groups"] == ["a", "b", "train20"]
    assert report["full"]["rows"] == 220
    assert report["full"]["grasp_counts"] == [198, 22]
    assert report["rehearsal"]["rows"] == 80
    assert report["rehearsal"]["grasp_counts"] == [80, 0]
    by_group = report["by_group"]
    assert tuple(by_group) == tuple(name for name, _ in given)
    current = by_group["current_corrections"]
    assert current["full"]["nearest_squared_distance"] == dict(min=1.0, mean=1.0, max=1.0)
    assert current["rehearsal"]["nearest_squared_distance"] == dict(min=9.0, mean=9.0, max=9.0)
    assert by_group["a"]["rehearsal"]["exact_matches"] == 0
    assert by_group["a"]["rehearsal"]["candidate_visits"] == 15 * 65
    for bank in ("full", "rehearsal"):
        assert by_group["b22"][bank]["unmatched_rows"] == 22
        assert by_group["b22"][bank]["nearest_squared_distance"] is None
    assert report["work"] == dict(
        rows_admitted=220,
        query_rows=440,
        candidate_visits=54292,
        distance_evaluations=43820,
        distance_coordinates=525840,
        exact_match_checks=0,
    )


def test_should_keep_support_invariant_to_changes_in_admitted_action_targets():
    given = _fixed_geometry()
    name, episode = given[0]
    altered = tuple(replace(row, action=(0.0, 0.0, 0.0, 1.0)) for row in episode.transitions)
    changed = ((name, replace(episode, transitions=altered)), *given[1:])

    assert readouts.summarize_complete_b22_feature_support(
        given
    ) == readouts.summarize_complete_b22_feature_support(changed)


def test_should_distinguish_an_underflowed_distance_from_an_exact_feature_match():
    original = (0.0,) * 12
    nearby = (0.0, 1e-200) + (0.0,) * 10
    support = readouts._same_grasp_support([original], [nearby])
    assert support["nearest_squared_distance"] == dict(min=0.0, mean=0.0, max=0.0)
    assert support["exact_matches"] == 0
    assert readouts._same_grasp_support([original], [nearby, original])["exact_matches"] == 1


@pytest.mark.parametrize("role", ["probe_train", "probe_test", "inner_guard", "final_test"])
def test_should_refuse_other_roles_before_feature_analysis(role, monkeypatch):
    given = groups()
    name, episode = given[0]

    def forbidden(*args, **kwargs):
        pytest.fail("invalid role reached feature analysis")

    monkeypatch.setattr(readouts, "_same_grasp_support", forbidden)
    with pytest.raises(ValueError, match="TRAIN"):
        readouts.summarize_complete_b22_feature_support(
            ((name, replace(episode, role=role)), *given[1:])
        )


@pytest.mark.parametrize(("column", "value"), [(0, 0.5), (11, 0.2), (7, 1.5), (1, 1e308)])
def test_should_refuse_invalid_ts12_coordinates_or_unrepresentable_distance(column, value):
    given = _fixed_geometry()
    name, episode = given[0]
    observation = list(episode.transitions[0].observation)
    observation[column] = value
    fixed = tuple(observation)
    rows = tuple(
        replace(row, observation=fixed, next_observation=fixed) for row in episode.transitions
    )

    with pytest.raises(ValueError, match="TS12 feature|distances must be finite"):
        readouts.summarize_complete_b22_feature_support(
            ((name, replace(episode, transitions=rows)), *given[1:])
        )
