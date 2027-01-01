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
With that original file, reproduce the bundled projection using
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

For a separate fresh study, install the native and MiniGrid extras, set
one CPU thread and inspect `python -B -m scripts.run_minigrid_on_policy --describe`.
The runner accepts `--output` with a fresh path. That path runs models
and environments. Only the original pinned report is bundled here.
