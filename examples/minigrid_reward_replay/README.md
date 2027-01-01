# Replaying the recurrent reward comparison

Run `circadian-reward-replay` after installing the base package, or use
`python -B -m scripts.replay_minigrid_on_policy` from the checkout.
No network, simulator, training or model checkpoint is needed. The CLI
recomputes rewards and terminal flags from every recorded action before
showing results. Use `--episode 2` to inspect a wrong-key demonstration,
or `--episode 788 --json` for the last probe and all scores by stage.

The replay uses the original seven actions and rotates each room back to
its starting orientation. The agent starts facing north. Positions use
column and row from the top left, both starting at zero. Each trace step
shows the state **after** the action. Positions and key possession are
reconstructed. Only actions, rewards, episode boundaries and metadata
come from the retained run. This checks outcomes without reproducing
camera observations, neural predictions or training.

## Origin and permitted use

Project-generated synthetic trajectories distributed under the repository
MIT license. The [recorded #705 run](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/705#issuecomment-8274514349)
used source commit `471ed4809ea4585ac06a890caccc0cf908b6cb82`.
Its complete 1,744,975-byte report had SHA256
`7539f23fa0f778e5ba9096ff49ee83acaef917072457a154b485396244fb95a4`.
The wheel includes this guide and the recorded projection. You can inspect
the comparison offline with the command above.

Regenerating the projection requires a full Git checkout and a separate
copy of the exact original report. From the checkout root, run the
[exporter](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/112b2cdd06d91517b1a945845d3d83d2f036bf85/tools/export_minigrid_reward_replay.py)
with the report path and a new output path in an existing directory. For example:

`python -B tools/export_minigrid_reward_replay.py on-policy-705.json new.json`.
The 211,807-byte projection has SHA256
`4f4e23b23c6839a6487c0e3e52b335a4e16ce60d677726d922cece92b76aca91`.

Episodes 1–4 are A demonstrations. Each seed from 76 through 79 then
has two 98-episode blocks, frozen followed by REINFORCE. Each block
starts with six greedy probes, followed by four stages of 16 sampled
TRAIN episodes and six greedy probes. The last four probes cover E and F.
The data retains all failures. It contains development probes and is
for inspection only. It grants no permission to train, replay into a
learner, select a model or evaluate final room D.

## Separate fresh study

`python -B -m scripts.run_minigrid_on_policy --describe` prints the plan
without starting a game. A fresh study requires a separate authorization,
the native and MiniGrid extras, one CPU thread and an unused `--output` path.
It trains new policies on live simulator episodes. The original #705 run
is spent. See [the checkout guide](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/master/docs/minigrid-key-door.md#fresh-reward-study-after-recorded-replay)
for the current source, resource limits and handling of incomplete results.
