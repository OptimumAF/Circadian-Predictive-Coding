"""Check fixed wiring, state reset, cue isolation and real simulator steps."""

import json
from typing import Any

import numpy as np
import pytest

from scripts.run_line_dynamics_demo import main
from src.adapters import line_sensorimotor as demo


def test_same_per_unit_degree_and_input_command_ports_for_sparse_controls():
    sensory, recurrent, command = demo._wiring()
    repeat = demo._wiring()[1]
    assert sensory.shape == (3, 8) and command.shape == (8, 4)
    assert not sensory.flags.writeable and not command.flags.writeable
    for name, matrix in recurrent.items():
        assert np.array_equal(matrix, repeat[name])
        assert not matrix.flags.writeable
    assert np.count_nonzero(recurrent["structured"], axis=0).tolist() == [2] * 8
    assert np.count_nonzero(recurrent["rewired"], axis=0).tolist() == [2] * 8
    assert np.count_nonzero(recurrent["rewired"], axis=1).tolist() == [2] * 8
    for label in ("structured", "rewired", "dense"):
        assert np.abs(recurrent[label]).sum(axis=1) == pytest.approx([0.84] * 8)
    assert np.count_nonzero(recurrent["dense"]) == 64
    assert np.count_nonzero(recurrent["no_recurrence"]) == 0


def test_initial_cue_survives_delay_with_recurrence_only():
    sensory, recurrent, command = demo._wiring()
    for name in ("structured", "no_recurrence"):
        responses = []
        for cue in (-1.0, 1.0):
            h, _ = demo._enter((0.0, cue, 0.0), np.zeros(8), sensory, recurrent[name], command)
            for _ in range(4):
                h, encoded = demo._enter((0.0, 0.0, 0.0), h, sensory, recurrent[name], command)
            responses.append(encoded)
        assert np.array_equal(responses[0], responses[1]) is (name == "no_recurrence")


def test_teacher_and_closed_loop_keep_the_goal_out_of_later_public_inputs():
    work = dict.fromkeys(
        (
            "teacher_steps_attempted",
            "teacher_steps_returned",
            "development_circuit_ticks",
            "development_steps_attempted",
            "development_steps_returned",
        ),
        0,
    )
    teacher = demo._teacher_episode(0, -2, 2, work)
    assert teacher[0] == ((0.0, -1.0, 0.0), None)
    assert all(public[1] == 0.0 for public, _ in teacher[1:])
    assert [target for _, target in teacher if target is not None] == [0, 0]
    assert work["teacher_steps_returned"] == 2
    sensory, recurrent, command = demo._wiring()
    readout = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
    trial: dict[str, Any] = {}
    demo._closed_loop(
        0, 2, 1, demo.FixedCircuit(sensory, recurrent["structured"], command), readout, trial, work
    )
    assert trial["success"] and trial["episode_return"] == 1.0
    assert [row["action"] for row in trial["actions"]] == [1, 1]
    assert all(public[1] == 0.0 for public in trial["public"][1:])
    assert trial["public"][-1] == (0.5, 0.0, 0.5)
    assert work["development_steps_returned"] == 2


def test_cli_describes_fixed_train_development_and_fidelity_without_run(monkeypatch, capsys):
    monkeypatch.setattr(demo, "run_demo", lambda: pytest.fail("unexpected circuit work"))
    assert main(["--sensorimotor", "--describe"]) == 0
    protocol = json.loads(capsys.readouterr().out)
    assert protocol["fidelity"] == "functional numerical sensorimotor circuit"
    assert len(protocol["train_cases"]) == 6
    assert len(protocol["development_cases"]) == 8
    assert not protocol["final_evaluation"]
