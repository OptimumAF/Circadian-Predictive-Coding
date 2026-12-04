"""Literal source and protocol controls without fitting on the UCI data."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripted_process_memory import scripted_rss_sampler
from scripts import run_optdigits_continual as demo
from src.core.learner_ports import TrainingDiagnostic
from src.infra import optdigits_stream as source


def _literal_rows():
    rows = np.zeros((1321, 65), dtype=np.uint8)
    for index in range(1320):
        rows[index, :4] = (16, index % 16, index // 16 % 16, index // 256)
        rows[index, -1] = index % 10
    rows[-1] = rows[0]
    return rows


def test_should_split_disjoint_roles_and_keep_the_exact_phase_transform():
    rows = _literal_rows()
    result = source._split_rows(rows)
    assert result.raw_duplicate_rows == 1
    assert [batch.context for batch in result.training] == ["A"] * 12 + ["B"] * 12 + [
        "A_return"
    ] * 12
    train_ids = []
    for index, batch in enumerate(result.training):
        ids = [int(row.split(":")[1]) for row in batch.row_ids]
        train_ids.extend(ids)
        assert set(ids) == set(range(index * 30, (index + 1) * 30))
        assert batch.role == "train" and batch.num_classes == 10
        assert sorted(batch.targets[:, 0]) == [digit for digit in range(10) for _ in range(3)]
        expected = rows[ids, :64].astype(np.float64) / 16
        if batch.context == "B":
            expected = np.roll(expected.reshape(-1, 8, 8), 2, axis=2).reshape(-1, 64)
        np.testing.assert_array_equal(batch.features, expected)
    assert set(train_ids) == set(range(1080))
    dev_a, dev_b = result.development
    assert set(dev_a.indices) == set(range(1080, 1200))
    assert set(dev_b.indices) == set(range(1200, 1320))
    assert np.bincount(dev_a.targets[:, 0].astype(int)).tolist() == [12] * 10
    assert np.bincount(dev_b.targets[:, 0].astype(int)).tolist() == [12] * 10
    assert [batch.row_ids for batch in result.training] == [
        batch.row_ids for batch in source._split_rows(rows).training
    ]


def test_should_refuse_transformed_pixels_that_duplicate_train_in_development():
    rows = _literal_rows()
    rows[1200, :64] = np.roll(rows[0, :64].reshape(8, 8), -2, axis=1).ravel()
    with pytest.raises(ValueError, match="development pixels duplicate"):
        source._split_rows(rows)


def test_should_refuse_test_source_and_unpinned_training_bytes(tmp_path, monkeypatch):
    test_file = tmp_path / "optdigits.tes"
    with pytest.raises(ValueError, match="optdigits.tra path"):
        source.read_optdigits_stream(test_file)
    path = tmp_path / "optdigits.tra"
    path.write_bytes(b"fake")
    monkeypatch.setattr(source, "SOURCE_BYTES", 4)
    monkeypatch.setattr(source, "_parse_rows", lambda raw: pytest.fail("failed pin reached parser"))
    with pytest.raises(ValueError, match="bytes differ"):
        source.read_optdigits_stream(path)


def test_should_validate_pixel_and_class_fields_before_array_construction(monkeypatch):
    monkeypatch.setattr(source, "SOURCE_ROWS", 1)
    line = b"0," * 64 + b"9\n"
    assert source._parse_rows(line).tolist() == [[0] * 64 + [9]]
    for bad_line in (b"17," + line[2:], line[:-2] + b"10\n", b"-1," + line[2:]):
        with pytest.raises(ValueError, match="row 0"):
            source._parse_rows(bad_line)


def test_should_describe_without_data_and_refuse_overwriting_existing_output(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(demo, "run", lambda *_: pytest.fail("entered run"))
    assert demo.main(["--describe"]) == 0
    protocol = json.loads(capsys.readouterr().out)
    assert protocol["training"] == dict(updates=36, rows=1080, rows_per_batch=30)
    assert protocol["development"] == dict(calls=8, rows=960, after_training_only=True)
    assert protocol["official_test_opened"] is False
    assert protocol["final_calls"] == protocol["probe_calls"] == 0
    path = tmp_path / "prior.json"
    path.write_text("prior")
    with pytest.raises(FileExistsError):
        demo.main(["--source", "unopened.tra", "--output", str(path)])
    assert path.read_text() == "prior"


@pytest.mark.parametrize("bad_receipt", [False, True])
def test_should_score_only_after_live_stream_finishes_with_exact_delayed_receipts(
    monkeypatch, tmp_path, bad_receipt
):
    data = source._split_rows(_literal_rows())
    stages = []

    class LiteralLearner:
        def __init__(self, policy):
            self.policy = policy
            self.updates = 0
            self.rows = 0

        def snapshot_state(self):
            return SimpleNamespace(
                completed_updates=self.updates, training_examples=self.rows, mistake_updates=0
            )

        def restore_state(self, state):
            self.updates = state.completed_updates
            self.rows = state.training_examples

        def fork(self):
            learner = LiteralLearner(self.policy)
            learner.restore_state(self.snapshot_state())
            return learner

        def train_batch(self, features, targets):
            original = data.training[self.updates]
            np.testing.assert_array_equal(features, original.features)
            np.testing.assert_array_equal(targets, original.targets)
            self.updates += 1
            self.rows += len(features)
            return TrainingDiagnostic("literal", 0.0)

        def predict(self, features):
            pytest.fail("the learner path cannot score or predict before stream sealing")

    class ObservedStream(demo.AttributionStream):
        def __init__(
            self,
            learner,
            training,
            heldout,
            *,
            checkpoint_updates,
            label_delay,
            budget,
            training_only,
            actor,
        ):
            assert training is data.training and heldout == () and training_only is True
            assert label_delay == 2 and checkpoint_updates == (0, 12, 24, 36)
            super().__init__(
                learner,
                training,
                heldout,
                checkpoint_updates=checkpoint_updates,
                label_delay=label_delay,
                budget=budget,
                training_only=training_only,
                actor=actor,
            )

        def run_until(self, updates):
            super().run_until(updates)
            stages.append(updates)

        def finish(self, *, score_progress=None):
            report = super().finish(score_progress=score_progress)
            if bad_receipt:
                report["applied_updates"][4]["arrived_at"] -= 1
            stages.append("finished")
            return report

    def predict(state, features):
        assert stages[:4] == [12, 24, 36, "finished"] and not bad_receipt
        stages.append(state.completed_updates)
        return np.full((len(features), 10), 0.1, dtype=np.float64)

    monkeypatch.setattr(demo, "read_optdigits_stream", lambda path: data)
    monkeypatch.setattr(demo, "PerceptronLearner", LiteralLearner)
    monkeypatch.setattr(demo, "AttributionStream", ObservedStream)
    monkeypatch.setattr(demo, "predict_perceptron", predict)
    monkeypatch.setattr(demo, "ProcessRssSampler", scripted_rss_sampler)
    result = demo.run(tmp_path / "literal.tra")
    assert result["work"]["charged_training_updates"] == 36
    assert result["work"]["charged_replay_rows"] == 0
    if bad_receipt:
        assert result["status"] == "incomplete" and "causal sequence" in result["reason"]
        assert result["work"]["development_calls_attempted"] == 0
        assert result["development"] == []
    else:
        assert result["status"] == "complete" and stages[4:] == [0, 0, 12, 12, 24, 24, 36, 36]
        assert result["work"]["development_rows_completed"] == 960
        assert result["source_unchanged"] and result["actor_unchanged"]
        assert set(result["accuracy_deltas"].values()) == {0.0}
