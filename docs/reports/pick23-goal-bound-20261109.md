# Opt-in held-cube translation assistance

The #453 Pick23 miss held the cube while its X and Z commands alternated.
The new software arm lets one frozen BP readout apply an explicit
current-goal bound before sending the learned command. It keeps the
unassisted arm as the default and identifies the assisted arm in its
report. [Prior transport diagnosis](pick23-transport-20261109.md) · [Accepted software evidence](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/454#issuecomment-6737648407)

`src/core/pick_cube_goal_bound.py` takes the same current executed TS12
features and normalized four-axis command used by the frozen runner.
When the official grasp flag is set, it constrains each XYZ axis to the
interval between zero and the current goal-minus-cube component.
The default controller and TS12 recipe use the same 0.1 m scale and
aligned axes. The function corrects a float32 cast toward zero when
nearest rounding would cross the bound. It preserves the gripper
command and passes through all four components before grasp or after
release. This controls requested motion in command space. Actual
cube movement depends on the simulator and controller.

The programmatic entry point in `scripts/maniskill_continuous_smoke.py`
reuses exact correction-free Pick23 scoring admission. A different
scoring role or mixed intervention fails before native creation.
Assisted reports record proposed, requested and returned actions with
separate control attempt and return counts. The existing history
commit consumes the actual returned action. A failed control or an
invalid return leaves its paid prefix in the receipt without advancing
history or starting another prediction.

```python
from pathlib import Path

from scripts.maniskill_continuous_smoke import run_frozen_rollout
from src.core.pick_cube_taskspace_history import PickCubeTaskSpaceHistoryRecipe

result = run_frozen_rollout(
    Path("pick23-assisted.json"),
    learner=frozen_bp,
    probe_train_seed=23,
    action_history_recipe=PickCubeTaskSpaceHistoryRecipe(),
    held_cube_goal_bound=True,
)
```

Supply an already admitted exact TS12 BP learner as `frozen_bp`.
The runner opens the output exclusively. The option is available only
through this programmatic entry point.

## Verification

```powershell
.venv/Scripts/python.exe -B -m pytest -o addopts= -q -p no:cacheprovider --basetemp=D:/Dev/_Temp/circadian-454-fixtures-final tests/test_pick_cube_goal_bound.py artifacts/runs/push-pick-return-owner-20261109/test_pick_owner.py
```

The first run returned 21 passes in 1.77 s (2.365 s host). The final run
returned 21 passes in 1.38 s (1.856 s host). The command used project and
`tests` on `PYTHONPATH`, single numerical threads and D: temporary paths.
Each run had 12 fake control attempts and 11 returns, including the
injected missing control and invalid return. Two literal H2 forwards
came from the reused owner fixtures. The new port checks use prescribed
predictions, with no weight initialization or training. Focused tests
cover both float32 rounding directions and a subnormal, incompatible
roles and options, default parity, continued history after assistance,
release, and paid failures.

Ruff format/check, Windows and Linux mypy and `git diff --check`
passed on the combined tree. The initial Windows mypy run rejected the
test keyword-dictionary annotation and the final run passed after
correction. Independent review accepted the scoped geometry, role
isolation, default and returned-action boundary. Local fixture receipts
are in `artifacts/runs/pick23-goal-bound-20261109/`. No SDK, original
inputs, fits, final evaluation, full suite, clean clone, CI or release
checks ran.

Next freeze one assisted Pick23 native readout with the reconstructed
#451 post-acquisition policy and the existing unassisted miss as the
comparison. Qualify the reconstructed state with the original fixed fit,
stored metrics and receipts before native work and charge the entire
reconstruction. Private weights were not exported in #451, so parity
must state exactly which saved quantities match. Keep any measured
benefit scoped to assisted control. Unassisted acquisition, recovery,
comparative CPC and release remain open in #18/#21/#23.
