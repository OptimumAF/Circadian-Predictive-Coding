"""Display saved schedule work only. No trigger, selection, scoring or model execution."""

from collections import Counter
from typing import Any

_Row = dict[str, Any]
_POLICIES = ("periodic", "adaptive", "no_sleep")
_METHODS = ("backprop", "pc", "neutral")
_ARMS = tuple(f"{m}_{p}" for p in _POLICIES for m in _METHODS) + (
    "backprop_12_no_sleep",
    "pc_12_no_sleep",
)


def _counts(row: _Row, **expected: int) -> None:
    for key, value in expected.items():
        if type(row[key]) is not int or row[key] != value:
            raise ValueError(f"schedule work mismatch: {key}")


def _events(opportunities: list[_Row]) -> dict[str, Counter[str]]:
    events: dict[str, Counter[str]] = {p: Counter() for p in _POLICIES}
    for index, opportunity in zip(range(1, 25), opportunities, strict=True):
        _counts(opportunity, epoch=(index - 1) % 12 + 1, global_epoch=index)
        selected = opportunity["selected_ids"]
        if (
            opportunity["phase"] != ("a" if index <= 12 else "b")
            or not isinstance(selected, list)
            or len(selected) != 2
            or selected[0] == selected[1]
            or not all(isinstance(value, str) and value for value in selected)
        ):
            raise ValueError("schedule opportunity or selected pair differs")
        for policy, decision in zip(_POLICIES, opportunity["decisions"], strict=True):
            outcome = decision["outcome"]
            attempted = outcome != "skipped"
            applied = selected if outcome == "accepted" else []
            if (
                decision["policy"] != policy
                or outcome not in ("accepted", "rolled_back", "skipped")
                or decision["attempted"] is not attempted
                or decision["proposed_replay_ids"] != (selected if attempted else [])
                or decision["applied_ids_by_method"] != dict.fromkeys(_METHODS, applied)
            ):
                raise ValueError("schedule decision or matched replay differs")
            _counts(decision, proposed_replay_updates=2 if attempted else 0)
            events[policy][outcome] += 1
    return events


def _seed(seed: _Row, expected: int) -> list[_Row]:
    _counts(seed, seed=expected)
    if seed["final_released"] is not False:
        raise ValueError("schedule seed released final roles")
    events = _events(seed["opportunities"])
    rows: list[_Row] = []
    executed = 0
    for name, method in zip(_ARMS, seed["methods"], strict=True):
        if method["name"] != name:
            raise ValueError("schedule arm order differs")
        # The two wide references do not subscribe to any controller. The three
        # matched heads share each commit, but only neutral pays for a rollback.
        head, policy = name.split("_", 1)
        counts = events.get(policy, Counter())
        width, parameters = (8, 33) if policy in events else (12, 49)
        commits = counts["accepted"]
        accepted = commits if head == "neutral" else 0
        rollbacks = counts["rolled_back"] if head == "neutral" else 0
        _counts(
            method,
            width_initial=width,
            width_final=width,
            width_peak=width,
            parameters_initial=parameters,
            parameters_final=parameters,
            parameters_peak=parameters,
            wake_updates=24,
            applied_replay_updates=2 * commits,
            rejected_executed_replay_updates=2 * rollbacks,
            controller_accepted_events=commits,
            sleep_attempts=accepted + rollbacks,
            guard_evaluations=2 * (accepted + rollbacks),
        )
        rows.append(
            {
                "seed": expected,
                "arm": name,
                "wake": method["wake_updates"],
                "applied": method["applied_replay_updates"],
                "rejected": method["rejected_executed_replay_updates"],
                "commits": method["controller_accepted_events"],
                "attempts": method["sleep_attempts"],
                "accepted": accepted,
                "rollbacks": rollbacks,
                "guard_evaluations": method["guard_evaluations"],
                "width_final": method["width_final"],
                "width_peak": method["width_peak"],
                "parameters_final": method["parameters_final"],
                "parameters_peak": method["parameters_peak"],
            }
        )
        executed += rows[-1]["wake"] + rows[-1]["applied"] + rows[-1]["rejected"]
    _counts(seed, executed_optimizer_updates=executed)
    return rows


def work_rows(result: _Row, work: _Row | None = None) -> list[_Row]:
    """Project the 33 pinned rows, counting each policy decision only at its owner."""
    try:
        rows = []
        for expected, seed in zip((79, 83, 89), result["seed_results"], strict=True):
            rows.extend(_seed(seed, expected))
        if work is not None:
            _counts(
                work,
                executed_optimizer_updates=sum(
                    s["executed_optimizer_updates"] for s in result["seed_results"]
                ),
                guarded_attempts=sum(r["attempts"] for r in rows),
                accepted_sleep_events=sum(r["accepted"] for r in rows),
                rolled_back_events=sum(r["rollbacks"] for r in rows),
                applied_replay_updates=sum(r["applied"] for r in rows),
                rejected_executed_replay_updates=sum(r["rejected"] for r in rows),
            )
        return rows
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("incomplete schedule work") from exc
