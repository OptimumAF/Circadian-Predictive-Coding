# Check the recorded reward comparison

This candidate check reproduces the scores of [study #705](minigrid-key-door.md#learning-from-sampled-rewards-after-four-demonstrations-705)
from actions. It also tests the console entry point in the base wheel. The
package is a development build. No release or publication is implied.

## Check the bundle in the checkout

Use PowerShell with Python 3.11 and the base requirements from the repository
root. Record the revision alongside the results. The [bundle](../examples/minigrid_reward_replay/README.md)
contains the original study reference, export instructions and a 211,807-byte
projection. The projection and reader ship together in the wheel.

```powershell
git rev-parse HEAD
$record = 'examples/minigrid_reward_replay/episodes.json'
$expected = '4f4e23b23c6839a6487c0e3e52b335a4e16ce60d677726d922cece92b76aca91'
if ((Get-Item $record).Length -ne 211807 -or
    (Get-FileHash $record -Algorithm SHA256).Hash -ne $expected) {
    throw 'Unexpected replay data'
}
python -B -m scripts.replay_minigrid_on_policy
if ($LASTEXITCODE) { throw 'Replay failed' }
python -B -m pytest -q tests/test_minigrid_action_replay.py tests/test_minigrid_reward_replay.py
if ($LASTEXITCODE) { throw 'Replay tests failed' }
```

If the size or hash differs, stop and record the revision and observed
values. Preserve both the input and the expected digest while investigating.

## Check the installed command

Use a clean disposable checkout and a fresh output directory on the build
volume. The following Windows example uses D for output. Building the wheel
and installing NumPy may need network access. After installation the replay
runs offline. Keep the wheel, its digest and the installed package list with
the source revision.

```powershell
$ErrorActionPreference = 'Stop'
$stage = Join-Path 'D:\Dev\_Temp' ('reward-replay-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $stage | Out-Null
python -B -m pip wheel --no-deps --wheel-dir $stage .
if ($LASTEXITCODE) { throw 'Build failed' }
$wheel = @(Get-ChildItem "$stage\*.whl")
if ($wheel.Count -ne 1) { throw 'Expected one wheel' }
Get-FileHash $wheel[0].FullName -Algorithm SHA256
python -B -m venv "$stage\env"
if ($LASTEXITCODE) { throw 'Environment creation failed' }
$bin = "$stage\env\Scripts"
Set-Location -LiteralPath $stage
& "$bin\python.exe" -B -m pip install $wheel[0].FullName
if ($LASTEXITCODE) { throw 'Install failed' }
& "$bin\python.exe" -B -m pip check
if ($LASTEXITCODE) { throw 'Dependency check failed' }
& "$bin\python.exe" -B -m pip freeze > packages.txt
& "$bin\python.exe" -I -B -c "import sys, pathlib, scripts, importlib.util as u; assert pathlib.Path(scripts.__file__).is_relative_to(sys.prefix); assert all(u.find_spec(n) is None for n in ('torch','minigrid','gymnasium','pygame'))"
if ($LASTEXITCODE) { throw 'Expected an isolated base installation' }
& "$bin\circadian-reward-replay.exe" > scores.txt
if ($LASTEXITCODE) { throw 'Summary failed' }
& "$bin\circadian-reward-replay.exe" --episode 788 --json > last.json
if ($LASTEXITCODE) { throw 'Trace failed' }
$x = Get-Content -Raw last.json | ConvertFrom-Json
if ($x.episodes -ne 788 -or $x.actions -ne 10100 -or
    $x.arms.frozen.sampled.'1 A'.successes -ne 61 -or
    $x.arms.reinforce.greedy.F.penalties -ne 1 -or
    $x.trace.number -ne 788 -or $x.trace.seed -ne 79 -or
    $x.trace.context -ne 'F-red') { throw 'Unexpected replay results' }
Get-Content scores.txt
```

## Which wheel passed on Windows?

The [#721 installation receipt](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/721#issuecomment-8277063658)
covers the development wheel built from `d6877a2a`. The first terminal session
ended for an unknown reason. The follow-up reused that wheel in a clean Windows
Python 3.11 environment with NumPy 2.4.6. The installed command verified all
788 episodes and 10,100 actions. The checkout and installed trajectory files
matched the digest above.

[#733](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/733) changed the
[training options](minigrid-key-door.md#fresh-reward-study-after-recorded-replay).
[#871](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/871) updated the
[bundled guide](../examples/minigrid_reward_replay/README.md). The earlier
`--describe` receipt covers the training command at `d6877a2a` only. Record
each new wheel's own digest even when the trajectories match.

## Interpret the results

Both arms missed every sampled B and C_train episode. Each solved 50 of 136
greedy probes. The two F scores illustrate why the replay keeps penalties.

| F probes | Successes | Total return |
| --- | ---: | ---: |
| Frozen | 2/8 | 0.875 |
| REINFORCE | 2/8 | −0.125 |

The check covers all episodes even when displaying one trace. It reconstructs
motion, rewards and terminal flags. It cannot recover camera observations,
model predictions or training. The file includes development probes. Exclude
it from learning and model selection. Room D remains sealed.

See the [decision record](adr/ADR-0642-offline-reward-replay.md) and
[model card](model-card.md#recorded-minigrid-reward-comparison).
Record failures and the exact revision tested on [#739](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/739).
Before a release, use the [release checklist](RELEASING.md#verify-the-candidate-revision)
to check manual CI and approvals for this revision. Track
[remaining validation work](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/33)
separately.
Passing this recipe alone establishes only recorded replay and installation.
