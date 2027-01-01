"""One separately budgeted scalar graph test for #852. No optimizer or task.

Take the literal input, compare each recurrence to an independent scalar reverse
sweep, and write small diagnostics to captured stdout even on a later mismatch.
"""

from math import exp, log, tanh
from typing import Any

import pytest

from src.adapters.torch_recurrent_learner import _forward
from src.adapters.torch_recurrent_reward import _reward_loss
from src.core.demonstration_episode import DemonstrationTransition
from src.core.policy_gradient_episode import PolicyGradientEpisode, policy_gradient_weights
from src.core.recurrent_reward_windows import (
    CreditPlan,
    CreditWindow,
    verify_recurrent_reward_windows,
)

ROWS = (1.0, 0.0, 0.0, 0.0, 0.0)
CUTS = (2, 4)
PARAMETERS = {
    "weight_input": (0.5,),
    "weight_recurrent": (0.75,),
    "bias_hidden": (0.125,),
    "weight_output": (0.5, -0.5),
    "bias_output": (0.0, 0.0),
}


def literal_packet() -> tuple[PolicyGradientEpisode, list[float], list[float]]:
    states = [0.0]
    for x in ROWS:
        states.append(tanh(0.5 * x + 0.75 * states[-1] + 0.125))
    probabilities = [1 / (1 + exp(-h)) for h in states[1:]]
    rows = tuple(
        DemonstrationTransition(t, (x,), 0, float(t == 4), (0.0,), t == 4, 2)
        for t, x in enumerate(ROWS)
    )
    packet = PolicyGradientEpisode(
        "literal-tail", "A", "train", rows, tuple((p, 1 - p) for p in probabilities), "terminal", 2
    )
    return packet, states, probabilities


def reverse(
    states: list[float], probabilities: list[float], cuts: tuple[int, ...], *, tail: bool = False
) -> list[float]:
    """Order matches the five input rows followed by the seven scalar parameter cells."""
    inputs = [0.0] * 5
    carried = wi = wr = bh = wo = bo = 0.0
    for t in reversed(range(5)):
        # The cut before t+1 blocks the next derivative, while the carried number still
        # multiplies the recurrent weight in the current step's local derivative.
        if t + 1 in cuts:
            carried = 0.0
        score = 0.0 if tail and t != 4 else (probabilities[t] - 1) / 16
        delta = (score + carried) * (1 - states[t + 1] ** 2)
        inputs[t] = 0.5 * delta
        wi += ROWS[t] * delta
        wr += states[t] * delta
        bh += delta
        wo += states[t + 1] * score
        bo += score
        carried = 0.75 * delta
    return [*inputs, wi, wr, bh, wo, -wo, bo, -bo]


def close(actual: Any, expected: Any) -> None:
    assert actual == pytest.approx(expected, rel=2e-5, abs=2e-6)


def read_derivatives(
    torch: Any, loss: Any, leaves: tuple[Any, ...], *, retain: bool = False
) -> list[float]:
    derivatives = torch.autograd.grad(loss, leaves, retain_graph=retain)
    return [value for block in derivatives for value in block.flatten().tolist()]


def evaluate(torch: Any, packet: PolicyGradientEpisode, cuts: tuple[int, ...]):
    """Read all scores on one fixed parameter tuple with the requested backward cuts."""
    parameters = {k: torch.tensor([v], requires_grad=True) for k, v in PARAMETERS.items()}
    x = torch.tensor(ROWS).view(5, 1).requires_grad_()
    leaves = (x, *parameters.values())
    weights = policy_gradient_weights(packet, 0.5)
    print("start", cuts, weights, flush=True)
    hidden = torch.zeros((1, 1))
    logits = []
    states = [(0.0,)]
    windows = []
    start = 0
    for t in range(5):
        if t in cuts:
            hidden = hidden.detach()
            start = t
        row, hidden = _forward(parameters, x[t : t + 1], hidden, check_finite=True)
        states.append((hidden.item(),))
        logits.append(row)
        print("row", cuts, t, states[-1], row.tolist(), flush=True)
        if t + 1 in cuts or t == 4:
            windows.append(
                CreditWindow(
                    packet.episode_id,
                    tuple(range(start, t + 1)),
                    "zero" if start == 0 else "detach",
                    states[start],
                    tuple(states[start + 1 :]),
                    weights[start : t + 1],
                    t == 4,
                )
            )
    values = torch.cat(logits)
    scores = -torch.log_softmax(values, dim=1)[:, 0] * torch.tensor(weights)
    loss = scores.sum()
    print("scores", cuts, scores.tolist(), loss.item(), flush=True)
    late = read_derivatives(torch, scores[-1], (x,), retain=True)
    print("last score input derivatives", cuts, late, flush=True)
    grads = read_derivatives(torch, loss, leaves)
    print("episode derivatives", cuts, grads, flush=True)
    assert all(leaf.grad is None for leaf in leaves)
    return CreditPlan(packet, 0.5, tuple(windows)), values.tolist(), scores.tolist(), late, grads


@pytest.mark.prospective_native
def test_late_reward_respects_only_backward_cuts(torch):
    """One CPU literal. The only reward arrives after both internal cuts."""
    print(
        "runtime", torch.__version__, torch.get_num_threads(), torch.get_default_dtype(), flush=True
    )
    assert torch.get_num_threads() == 1
    assert torch.get_default_dtype() == torch.float32
    packet, states, probabilities = literal_packet()
    full, original_logits, reference, intact_tail, intact = evaluate(torch, packet, ())
    truncated, cut_logits, control, cut_tail, cut = evaluate(torch, packet, CUTS)
    receipt = verify_recurrent_reward_windows(
        full, truncated, release_id=packet.episode_id, hidden_width=1, unroll=2
    )
    print("declared", receipt, flush=True)
    assert receipt.coefficients == (0.0625,) * 5
    assert (
        receipt.full.reachable_state_score_pairs,
        receipt.truncated.reachable_state_score_pairs,
    ) == (15, 7)
    assert (
        receipt.full.later_reward_pairs_across_cuts,
        receipt.truncated.later_reward_pairs_across_cuts,
    ) == (0, 4)
    close([s[0] for s in full.windows[0].hidden_after], states[1:])
    assert original_logits == cut_logits
    assert reference == control
    close(reference, [-log(p) / 16 for p in probabilities])

    # Bind the scalar and window checks to the adapter's actual private loss, without SGD.
    parameters = {k: torch.tensor([v], requires_grad=True) for k, v in PARAMETERS.items()}
    inputs = torch.tensor(ROWS).view(5, 1).requires_grad_()
    loss = _reward_loss(parameters, inputs, packet, receipt.coefficients, 1)
    print("original loss", loss.item(), flush=True)
    original = read_derivatives(torch, loss, (inputs, *parameters.values()))
    print("original derivatives", original, flush=True)
    assert all(item.grad is None for item in (inputs, *parameters.values()))
    close(loss.item(), sum(reference))
    close(original, intact)
    close(intact, reverse(states, probabilities, ()))
    close(cut, reverse(states, probabilities, CUTS))
    close(intact_tail, reverse(states, probabilities, (), tail=True)[:5])
    close(cut_tail, reverse(states, probabilities, CUTS, tail=True)[:5])
    assert cut_tail[:4] == [0.0] * 4
    assert min(abs(intact_tail[0]), abs(intact_tail[4]), abs(cut_tail[4])) > 1e-5
    assert abs(intact[6] - cut[6]) > 1e-5
    close(cut[8:], intact[8:])
