# ADR-0642 — Verify recorded MiniGrid rewards offline

Accepted for the #705 inspection workflow under [#739](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/739).

## Context

Reviewers need to check the frozen and REINFORCE outcomes on a base install.
A fresh policy run requires the native and MiniGrid extras and produces new
evidence. The original actions let reviewers check the reported outcomes offline.

## Decision

The [exporter](../../tools/export_minigrid_reward_replay.py) checks the SHA-256
of the complete #705 report and accepts only closed, complete episodes. It
projects their identities, roles, stages, rooms, cues, actions, rewards, returns
and end flags into `episodes.json`. The [replay guide](../../examples/minigrid_reward_replay/README.md)
records the source commit and both hashes. Only regenerating this projection
requires the original report.

The [CLI](../../scripts/replay_minigrid_on_policy.py) verifies the projection
hash and the embedded source digest. It checks all 788 scheduled episodes and
10,100 actions even when a reader requests one trace. The [core replay](../../src/core/minigrid_action_replay.py)
reconstructs position, heading, key possession and door state in canonical
coordinates. It derives step rewards, termination and timeout from the actions
and layout rules. The CLI compares these outcomes and summed returns with
the record before reporting scores.

## Consequences

Readers can inspect failures and verify scoring offline. Camera observations,
policy predictions and learning updates remain outside this check. The bundle
mixes TRAIN trajectories with development probes. Use it only for inspection.
Exclude all rows from learner replay, fitting, model selection and final
evaluation. Room D stays sealed.

See the [candidate instructions](../reward-replay-candidate.md) for verification.
