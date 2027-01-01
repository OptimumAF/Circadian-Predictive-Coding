"""Opt-in synthetic TRAIN bank composition. No environment, learner or scientific results."""

from collections.abc import Callable
from dataclasses import dataclass

from src.app.context_joint_rehearsal import RecurrentJointReplayPolicy, prepare_recurrent_rehearsal
from src.core.circadian_predictive_coding import ReplayRetentionBudget
from src.core.demonstration_episode import (
    DemonstrationEpisode,
    DemonstrationTransition,
    EpisodeReplaySchema,
    encode_episode,
)
from src.core.replay_retention import ReplayRetentionPolicy
from src.core.shared_replay_schedule import SharedReplayBuffer


@dataclass
class Ledger:
    """Attempted scripted work, including requests whose callback raises."""

    wake_calls: int = 0
    joint_calls: int = 0
    rows: int = 0
    resets: int = 0
    check_calls: int = 0
    responses: int = 0


Roster = tuple[tuple[str, str], ...]
Fit = Callable[[str, tuple[DemonstrationEpisode, ...]], object]
Check = Callable[[int, Roster], tuple[bool, ...]]


@dataclass(frozen=True)
class Checkpoint:
    point: int
    current: str
    roster: Roster
    successes: tuple[bool, ...]
    simultaneous: tuple[bool | None, bool | None]
    both: bool | None


def _arrival(point: int, context: str, cue: str) -> DemonstrationEpisode:
    # One invented public cue and a synthetic pixel. Returning A repeats
    # features and actions with a new arrival ID.
    color = -0.2 if cue == "blue" else -1.0
    frame = (0.2, color, -1.0, "ABC".index(context) / 5 - 1) + (-1.0,) * 144
    rows = tuple(DemonstrationTransition(i, frame, i % 7, 0.0, frame, i == 8, 7) for i in range(9))
    return DemonstrationEpisode(f"{point}-{cue}", context, "train", rows, 7)


def _checkpoint(
    point: int,
    current: str,
    acquired: dict[tuple[str, str], bool],
    check: Check,
    ledger: Ledger,
) -> Checkpoint:
    roster = tuple((name, cue) for name in "ABC"[: point // 2] for cue in ("blue", "red"))
    ledger.check_calls += 1
    ledger.responses += len(roster)
    answers = check(point, roster)
    if (
        type(answers) is not tuple
        or len(answers) != len(roster)
        or any(type(answer) is not bool for answer in answers)
    ):
        raise ValueError("expected one exact boolean per arrived context and cue")
    now = dict(zip(roster, answers, strict=True))

    def simultaneous(cue: str) -> bool | None:
        old = [key for key in roster if key[1] == cue and key[0] != current]
        if not old or not all(acquired[key] for key in old):
            return None
        return now[current, cue] and all(now[key] for key in old)

    pair = (simultaneous("blue"), simultaneous("red"))
    for key in roster:
        # Later successes cannot retroactively qualify a missed introduction.
        acquired.setdefault(key, now[key])
    return Checkpoint(point, current, roster, answers, pair, None if None in pair else all(pair))


def run_bank(*, consent: bool, fit: Fit, check: Check, ledger: Ledger) -> tuple[Checkpoint, ...]:
    """Run the fixed script once with trusted inert callbacks and an empty attempt ledger."""
    if (
        consent is not True
        or type(ledger) is not Ledger
        or any(type(value) is not int or value != 0 for value in vars(ledger).values())
    ):
        raise ValueError("explicit consent and a fresh ledger are required")
    if not callable(fit) or not callable(check):
        raise ValueError("scripted fit and check callbacks required")
    schema = EpisodeReplaySchema(148, 9, 7)
    bank = SharedReplayBuffer(
        schema.encoded_dim,
        ReplayRetentionBudget(8, 8 * (schema.encoded_dim + 1) * 8),
        ReplayRetentionPolicy("recent_fifo"),
    )
    policy = RecurrentJointReplayPolicy()
    acquired: dict[tuple[str, str], bool] = {}
    results = []

    def charge(kind: str, episodes: tuple[DemonstrationEpisode, ...]) -> None:
        if kind == "wake":
            ledger.wake_calls += 1
        else:
            ledger.joint_calls += 1
        ledger.rows += sum(len(episode.transitions) for episode in episodes)
        ledger.resets += len(episodes)
        if fit(kind, episodes) is not None:
            raise ValueError("scripted fit must return None")

    for phase, current in enumerate("ABCA"):
        for index, cue in enumerate(("blue", "red"), start=1):
            point = 2 * phase + index
            episode = _arrival(point, current, cue)
            charge("wake", (episode,))
            # Only earlier arrivals are eligible. Never pool cues or flatten
            # raw episode boundaries, even on the repeated A phase.
            _, joint, _ = prepare_recurrent_rehearsal(
                policy, schema, bank.select_recent(8), episode, 27
            )
            expected = (
                ()
                if phase == 0
                else tuple(f"{point - 2 * offset}-{cue}" for offset in range(min(phase + 1, 3)))
            )
            if tuple(item.episode_id for item in joint) != expected:
                raise ValueError("incomplete or reordered same-cue bank")
            if joint:
                charge("joint", joint)
            bank.observe_train_batch(*encode_episode(episode, schema))
        results.append(_checkpoint(2 * phase + 2, current, acquired, check, ledger))
    return tuple(results)
