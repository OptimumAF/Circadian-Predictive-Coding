"""Exercise a fixed native smoke from a freshly installed project wheel."""

from importlib.metadata import version
from importlib.util import find_spec
import json
from math import isfinite
from pathlib import Path
import sys

import numpy as np
import torch

import src
from src.adapters import torch_feature_learner as native


def main() -> None:
    installed = Path(sys.prefix).resolve()
    origins = {}
    for name, module in {"project": src, "native": native, "torch": torch, "numpy": np}.items():
        filename = module.__file__
        assert type(filename) is str
        origins[name] = str(Path(filename).resolve())
    assert sys.prefix != sys.base_prefix and sys.flags.isolated
    assert all(Path(path).is_relative_to(installed) for path in origins.values())
    assert torch.version.cuda is None and torch.version.hip is None
    assert all(
        find_spec(name) is None for name in ("torchvision", "minigrid", "gymnasium", "mani_skill")
    )
    torch.set_num_threads(1)

    learner = native.TorchFeatureLearner(native.TorchFeaturePolicy("bp", 2, 3, 17))
    features = np.array([[0.25, -0.5], [-0.25, 0.5]], dtype=np.float64)
    targets = np.array([[0.0], [1.0]], dtype=np.float64)
    cold = learner.predict(features)
    diagnostic = learner.train_batch(features, targets)
    state = learner.snapshot_state()
    result = learner.predict(features)
    assert diagnostic.definition == native.TORCH_CE_ID and isfinite(diagnostic.value)
    assert state.completed_updates == 1 and state.training_examples == 2
    assert result.shape == (2, 1) and np.isfinite(result).all()
    assert not np.array_equal(cold, result)
    logits = torch.from_numpy(learner.predict_logits(features)).to(torch.float32)
    probabilities = torch.softmax(logits, dim=1).numpy()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, rtol=1e-7)
    np.testing.assert_array_equal(probabilities[:, 1:2], result)

    sibling = learner.fork()
    assert sibling is not learner
    np.testing.assert_array_equal(sibling.predict(features), result)
    sibling.restore_state(state)
    np.testing.assert_array_equal(sibling.predict(features), result)
    assert sibling.completed_updates == 1 and sibling.training_examples == 2
    print(
        json.dumps(
            dict(
                python=sys.version.split()[0],
                project=version("circadian-predictive-coding"),
                torch=torch.__version__,
                backend="cpu",
                origins=origins,
                updates=state.completed_updates,
                train_rows=state.training_examples,
                exact_restore=True,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
