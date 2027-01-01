"""Check the resource equations using stored byte counts and integer examples only."""

import json

import pytest

from scripts.estimate_sparse_recurrence_resources import estimate, main


@pytest.mark.parametrize(
    ("units", "sparse", "dense"),
    [(300, 28_800, 720_000), (3_000, 288_000, 72_000_000)],
)
def test_graph_payload_reproduces_the_two_published_tiers(units, sparse, dense):
    report = estimate(units, 4)
    assert report["edges"] == units * 4
    assert report["graph_bytes"] == sparse
    assert report["dense_matrix_bytes"] == dense
    assert report["graph_bytes"] == report["index_bytes"] + report["weight_bytes"]
    assert report["eligibility_bytes"] == report["remote_bytes_per_tick"] == 0


def test_distinguish_paired_comparison_buffers_from_one_sparse_worker():
    report = estimate(3_000, 4, history=100)
    assert report["graph_bytes"] == 288_000
    assert report["state_bytes"] + report["drives_bytes"] == 216_000
    assert 2 * report["history_bytes"] == 4_800_000
    assert report["products_bytes"] == 96_000
    assert report["working_bytes"] == 3_024_000


def test_one_checkpoint_saves_one_state_and_the_next_tick():
    # Two units, two directed edges and one cross-partition value per tick.
    fixed = estimate(2, 1, remote_edges=1)
    assert fixed["graph_bytes"] == 48
    assert fixed["working_bytes"] == 48 + 32 + 128 + 16
    assert fixed["checkpoint_bytes"] == 48 + 16 + 128 + 8
    assert fixed["rotating_checkpoint_bytes"] == 400
    assert fixed["remote_bytes_per_tick"] == 8
    traced = estimate(2, 1, history=3, remote_edges=1, eligibility=True)
    assert traced["eligibility_bytes"] == 16
    assert traced["history_bytes"] == 48
    assert traced["working_bytes"] - fixed["working_bytes"] == 64
    assert traced["checkpoint_bytes"] - fixed["checkpoint_bytes"] == 16


def test_hypothetical_scale_uses_exact_bytes_and_detects_pair_index_overflow():
    units = 86_000_000_000
    report = estimate(units, 1_000, history=100, remote_edges=86_000_000_000_000, eligibility=True)
    assert report["edges"] == 86_000_000_000_000
    assert report["weight_bytes"] == 688_000_000_000_000
    assert report["index_bytes"] == 1_376_000_000_000_000
    assert report["graph_bytes"] == 2_064_000_000_000_000
    assert report["history_bytes"] == 68_800_000_000_000
    assert report["eligibility_bytes"] == report["remote_bytes_per_tick"] == report["weight_bytes"]
    assert report["dense_matrix_bytes"] == 59_168_000_000_000_000_000_000
    assert report["packed_pair_fits_int64"] is False


def test_largest_packed_pair_index_uses_both_endpoints():
    assert estimate(3_037_000_499, 1)["packed_pair_fits_int64"] is True
    assert estimate(3_037_000_500, 1)["packed_pair_fits_int64"] is False


def test_empty_graph_and_single_self_edge():
    assert estimate(1, 0)["graph_bytes"] == 0
    assert estimate(1, 1)["graph_bytes"] == 24


@pytest.mark.parametrize(
    "changes",
    [
        {"units": True},
        {"units": 0},
        {"units": 2**63 + 1},
        {"fan_in": -1},
        {"fan_in": 6},
        {"history": 1.0},
        {"history": -1},
        {"remote_edges": -1},
        {"remote_edges": 11},
        {"units": 1, "fan_in": 1, "remote_edges": 1},
        {"eligibility": 1},
    ],
)
def test_reject_malformed_or_impossible_counts(changes):
    with pytest.raises(ValueError):
        estimate(**({"units": 5, "fan_in": 2} | changes))


def test_cli_prints_the_assumptions_and_handles_invalid_cuts(capsys):
    args = [
        "--units",
        "4",
        "--fan-in",
        "2",
        "--history",
        "3",
        "--remote-edges",
        "8",
        "--eligibility",
    ]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out) == estimate(
        4, 2, history=3, remote_edges=8, eligibility=True
    )
    with pytest.raises(SystemExit, match="2"):
        main(["--units", "4", "--fan-in", "2", "--remote-edges", "9"])
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "remote_edges" in captured.err
