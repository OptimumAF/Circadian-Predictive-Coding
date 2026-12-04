"""Pinned official ncps LTC circuit behind the shared delayed-cue contract."""

from hashlib import sha256
from importlib import import_module, metadata
from typing import Any

import numpy as np

from src.adapters.line_sensorimotor import Observation
from src.core.coupled_energy import Array

NCP_VERSION = "1.0.1"
NCP_WHEEL_SHA256 = "249b2a62c38608df62d454fe20f4e880f74c27ef97ea3a45e101d47b1b273fb5"
WIRING = dict(
    inter_neurons=4,
    command_neurons=4,
    motor_neurons=4,
    sensory_fanout=2,
    inter_fanout=2,
    recurrent_command_synapses=4,
    motor_fanin=2,
    seed=28,
)
STATE_WIDTH = 12
OUTPUT_WIDTH = 4


def native_description() -> dict[str, Any]:
    return dict(
        package="ncps",
        version=NCP_VERSION,
        wheel_sha256=NCP_WHEEL_SHA256,
        wiring=WIRING.copy(),
        model="official ncps.torch.LTC",
        solver_unfolds=6,
        elapsed_tick=1.0,
        torch_seed=28,
        trainable_native_weights=0,
    )


class NativeNcpCircuit:
    def __init__(self) -> None:
        try:
            installed = metadata.version("ncps")
            if installed != NCP_VERSION:
                raise ValueError(f"official NCP requires ncps {NCP_VERSION}")
            self._torch = import_module("torch")
            wirings = import_module("ncps.wirings")
            port = import_module("ncps.torch")
        except (ImportError, metadata.PackageNotFoundError) as error:
            raise ValueError(
                "official NCP requires the local pinned ncps and CPU Torch packages"
            ) from error
        if self._torch.version.cuda is not None:
            raise ValueError("official NCP reference requires a CPU Torch build")
        self._rng = self._torch.random.get_rng_state().clone()
        self._wiring = wirings.NCP(**WIRING)
        with self._torch.random.fork_rng(devices=[]):
            self._torch.manual_seed(28)
            self._model = port.LTC(3, self._wiring)
        self._model.eval().requires_grad_(False)
        self._initial_state = self._digest()

    def _digest(self) -> str:
        h = sha256()
        for name, tensor in self._model.state_dict().items():
            h.update(name.encode("utf-8"))
            h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def reset(self) -> Array:
        return np.zeros(STATE_WIDTH, dtype=np.float64)

    def advance(self, observation: Observation, state: Array) -> tuple[Array, Array]:
        torch = self._torch
        public = torch.tensor(observation, device="cpu", dtype=torch.float32).reshape(1, 1, 3)
        hidden = torch.tensor(state, device="cpu", dtype=torch.float32).reshape(1, STATE_WIDTH)
        with torch.inference_mode():
            commands, next_state = self._model(public, hidden)
        if tuple(commands.shape) != (1, 1, OUTPUT_WIDTH) or tuple(next_state.shape) != (
            1,
            STATE_WIDTH,
        ):
            raise ValueError("official NCP returned an unexpected state or motor shape")
        command = np.asarray(commands[0, 0].numpy(), dtype=np.float64)
        next_hidden = np.asarray(next_state[0].numpy(), dtype=np.float64)
        if not np.isfinite(command).all() or not np.isfinite(next_hidden).all():
            raise ValueError("official NCP returned nonfinite native state")
        return next_hidden, command

    def receipt(self, weights: Array) -> dict[str, Any]:
        original = self._digest() == self._initial_state
        rng = self._torch.equal(self._torch.random.get_rng_state(), self._rng)
        if (
            not original
            or not rng
            or any(tensor.requires_grad for tensor in self._model.parameters())
        ):
            raise ValueError("official NCP native weights, gradients or caller RNG changed")
        native = list(self._model.state_dict().values())
        return dict(
            native_parameters=int(sum(value.numel() for value in self._model.parameters())),
            native_storage_bytes=int(sum(value.numel() * value.element_size() for value in native)),
            fitted_motor_bytes=weights.nbytes,
            internal_edges=int(np.count_nonzero(self._wiring.adjacency_matrix)),
            sensory_edges=int(np.count_nonzero(self._wiring.sensory_adjacency_matrix)),
            native_state_sha256=self._initial_state,
            frozen_native_state=original,
            torch_rng_unchanged=bool(rng),
            torch_version=self._torch.__version__,
        )
