"""Episode-local timing interventions for the frozen MiniGrid return policy."""

from typing import Any

from src.adapters.minigrid_return_gru import Observation, ReturnGRU, public_features


class TimingPolicy:
    """Keep raw proposals separate from actions executed on the guided approach."""

    def __init__(self, model: ReturnGRU, *, repeat_blank: bool, guided: bool) -> None:
        self._model = model
        self._repeat_blank = repeat_blank
        self._guided = guided
        self._previous_blank = False
        self.proposals: list[int] = []
        self.repeated: list[bool] = []
        self.guided_steps = 0
        self.branch_index: int | None = None

    def act(self, observation: Observation, hidden: Any) -> tuple[int, Any]:
        """Choose one native action. The caller advances physics on every frame."""
        features = public_features(observation)
        # Each lateral key contributes two color flags in the public encoder.
        if self.branch_index is None and any(features[2:4]) and any(features[4:6]):
            self.branch_index = len(self.proposals)

        blank = not any(features)
        repeat = self._repeat_blank and self._previous_blank and blank
        if repeat:
            # A forced forward move can differ from the network's last proposal.
            action = self.proposals[-1]
        else:
            action, hidden = self._model.act(observation, hidden)
        self.proposals.append(action)
        self.repeated.append(repeat)
        self._previous_blank = blank

        if self._guided and self.branch_index is None:
            self.guided_steps += 1
            return 2, hidden
        return action, hidden
