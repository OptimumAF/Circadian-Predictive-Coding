"""One fixed removal family; bounded captures add no training or score calls."""

from copy import deepcopy
from dataclasses import fields, is_dataclass
import json
import os
from pathlib import Path
import sys
import threading
from time import monotonic, sleep
import traceback
from typing import Any
from unittest.mock import patch
from contextlib import ExitStack


class NativeCapExceeded(BaseException):
    """Bypass ordinary per-arm Exception handlers after profile refusal."""


def main():
    stage = Path(__file__).resolve().parent
    with (stage / "NATIVE_SPENT").open("x") as out:
        out.write("one192update1200row case; no retry\n")
    (stage / "native-trainer-pid.txt").write_text(str(os.getpid()))
    waiting = monotonic()
    while not (stage / "native-trainer-ready").exists():
        if monotonic() - waiting > 3:
            raise RuntimeError("actual trainer supervisor missing")
        sleep(0.005)
    started = monotonic()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(stage.parents[2]))
    evidence: dict[str, Any] = dict(status="incomplete", reason=None, arms=[])
    code = 1
    caps = dict(
        train=(192, 1200),
        energy=(864, 5400),
        bp_gradient=(96, 600),
        latent_initialization=(144, 900),
        score=(64, 4096),
    )
    counts = {
        k: dict(attempted_calls=0, returned_calls=0, attempted_rows=0, returned_rows=0)
        for k in caps
    }
    violations = []
    current: dict[str, Any] = {}
    try:
        import numpy as np
        import src.app.coupled_attribution as application
        from src.adapters import stream_rehearsal_pilot as rehearsal
        from src.adapters import stream_removal_confirmation as confirmation
        from src.adapters.coupled_learners import CoupledLearner
        from src.adapters.matched_backprop_learner import MatchedBackpropLearner
        from scripts.run_stream_rehearsal_pilot import main as cli_main

        frozen = json.loads((stage / "protocol.json").read_text())
        assert confirmation.describe_protocol() == frozen

        def pack(value):
            if isinstance(value, np.ndarray):
                return value.tolist()
            if is_dataclass(value) and not isinstance(value, type):
                return {f.name: pack(getattr(value, f.name)) for f in fields(value)}
            if isinstance(value, dict):
                return {str(k): pack(v) for k, v in value.items()}
            if isinstance(value, (tuple, list)):
                return [pack(v) for v in value]
            if isinstance(value, np.generic):
                return value.item()
            return value

        def refuse(message):
            violations.append(message)
            raise NativeCapExceeded(message)

        def boundary():
            if monotonic() - started >= 60:
                refuse("native whole-body60s exhausted")

        def profile(frame, event, arg):
            if event not in ("call", "return"):
                return
            path = frame.f_code.co_filename.replace("\\", "/")
            name = frame.f_code.co_name
            kind = None
            if name == "train_batch" and path.endswith(
                ("/adapters/coupled_learners.py", "/adapters/matched_backprop_learner.py")
            ):
                kind = "train"
                rows = len(frame.f_locals["features"])
            elif name == "evaluate_coupled" and path.endswith("/core/coupled_energy.py"):
                kind = "energy"
                rows = len(frame.f_locals["features"])
            elif name == "evaluate_matched_backprop" and path.endswith("/core/matched_backprop.py"):
                kind = "bp_gradient"
                rows = len(frame.f_locals["features"])
            elif (
                name == "feedforward_latents"
                and path.endswith("/core/coupled_energy.py")
                and frame.f_back is not None
                and frame.f_back.f_code.co_name == "_training_evaluation"
            ):
                kind = "latent_initialization"
                rows = len(frame.f_locals["features"])
            elif name == "predict" and path.endswith(
                ("/adapters/coupled_learners.py", "/adapters/matched_backprop_learner.py")
            ):
                kind = "score"
                rows = len(frame.f_locals["features"])
            if event == "call":
                boundary()
                if name in ("run_fresh_task_probe", "diagnose_activations", "svd") and (
                    "/src/" in path or "/numpy/" in path
                ):
                    refuse("unplanned probe/health/SVD")
                if name == "__init__" and path.endswith("/subprocess.py"):
                    refuse("nested child forbidden")
            if kind is None:
                return
            counter = counts[kind]
            if event == "call":
                max_calls, max_rows = caps[kind]
                if (
                    counter["attempted_calls"] >= max_calls
                    or counter["attempted_rows"] + rows > max_rows
                ):
                    refuse(kind + " pre-entry budget")
                counter["attempted_calls"] += 1
                counter["attempted_rows"] += rows
            elif arg is not None:
                counter["returned_calls"] += 1
                counter["returned_rows"] += rows

        original_one = rehearsal._run_one

        def one(row, *args, **kwargs):
            current.clear()
            current.update(
                policy=row["policy"],
                method=row["method"],
                training=[],
                final=[],
                source_states=[],
                checkpoints=[],
                updates=[],
                scores=[],
            )
            evidence["arms"].append(current.copy())
            # Keep the same bounded lists in the exported record.
            return original_one(row, *args, **kwargs)

        original_stream = rehearsal.run_attribution_stream

        def stream(source, training, final, **kwargs):
            current["training"].extend(deepcopy(training))
            current["final"].extend(deepcopy(final))
            current["source_states"].append(source.snapshot_state())
            try:
                return original_stream(source, training, final, **kwargs)
            finally:
                current["source_states"].append(source.snapshot_state())

        original_score = application._score_checkpoints

        def score(learner, states, training, heldout, budget, **kwargs):
            current["checkpoints"].extend(deepcopy(states))
            return original_score(learner, states, training, heldout, budget, **kwargs)

        def train(original):
            def call(self, features, targets):
                record = dict(
                    features=features.copy(),
                    targets=targets.copy(),
                    before=self.snapshot_state(),
                    status="attempted",
                )
                current["updates"].append(record)
                result = original(self, features, targets)
                record.update(status="returned", after=self.snapshot_state(), diagnostic=result)
                return result

            return call

        def predict(original):
            def call(self, features):
                record = dict(
                    features=features.copy(), state=self.snapshot_state(), status="attempted"
                )
                current["scores"].append(record)
                result = original(self, features)
                record.update(status="returned", probabilities=result.copy())
                return result

            return call

        sys.argv = ["run_stream_rehearsal_pilot", "--run", "--scenario", "removal-confirmation"]
        sys.setprofile(profile)
        try:
            with ExitStack() as stack:
                stack.enter_context(patch.object(rehearsal, "_run_one", one))
                stack.enter_context(patch.object(rehearsal, "run_attribution_stream", stream))
                stack.enter_context(patch.object(application, "_score_checkpoints", score))
                for cls in (CoupledLearner, MatchedBackpropLearner):
                    stack.enter_context(patch.object(cls, "train_batch", train(cls.train_batch)))
                    stack.enter_context(patch.object(cls, "predict", predict(cls.predict)))
                code = cli_main()
        finally:
            sys.setprofile(None)
        boundary()
        assert not violations and len(evidence["arms"]) == 8
        assert all(
            c["attempted_calls"] == c["returned_calls"] == caps[k][0]
            and c["attempted_rows"] == c["returned_rows"] == caps[k][1]
            for k, c in counts.items()
        )
        assert threading.active_count() == 1
        evidence.update(status="complete" if code == 0 else "incomplete")
    except BaseException as error:
        code = 1
        evidence["reason"] = f"{type(error).__name__}: {error}"
        traceback.print_exc()
    finally:
        sys.setprofile(None)
        evidence.update(
            physical_work=counts,
            violations=violations,
            seconds=monotonic() - started,
            pid=os.getpid(),
            final_threads=threading.active_count(),
        )
        # pack is defined after import; retain even pre-import failures as text.
        payload = pack(evidence) if "pack" in locals() else evidence
        raw = json.dumps(payload, allow_nan=False, indent=2)
        if len(raw.encode("utf8")) > 24 * 1024**2:
            raise RuntimeError("capture storage exceeded")
        with (stage / "native-trajectories.json").open("x", encoding="utf8") as out:
            out.write(raw)
        with (stage / "native-resources.json").open("x", encoding="utf8") as out:
            json.dump({k: v for k, v in payload.items() if k != "arms"}, out, indent=2)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
