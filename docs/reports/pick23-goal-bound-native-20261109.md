# Pick23 assisted native readout

The single assisted native run finished closer to the goal than the
accepted unassisted run. Both exhausted 50 controls with zero reward.
The study completed and passed independent pre-run and terminal review.
Its native outcome is a miss.
[Accepted issue evidence](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/455#issuecomment-6737799687) · [Software arm](pick23-goal-bound-20261109.md)

| Pick23 probe TRAIN | Saved unassisted #451 | Assisted #455 |
| --- | ---: | ---: |
| Controls / measured controller physics | 50 / 250 | 50 / 250 |
| Closest distance | 34.091 mm at control 31 | 33.155 mm at control 50 |
| Final distance | 63.140 mm | 33.155 mm |
| Entered 25 mm reference | No | No |
| Sparse return / outcome | 0 / truncated | 0 / truncated |

The new run matched all ten unassisted raw observations, float32
commands and full returned records through the first grasp. Assistance
then changed all 40 held commands beginning at control 11. The returned
actions stayed in the held goal interval, retained the gripper command,
and joined the existing causal history. The lead checked the saved
assisted trace once (176,973 B) and confirmed the final grasp flag
and goal-minus-cube residual of (−33.084, 0.453, 2.129) mm. The final
learned XYZ proposal was (+0.004834, −0.065354, −0.007466) in normalized
units, pointing away on each axis. The bound converted it to zero XYZ.

The final distance improved by 29.985 mm. The closest approach improved
by only 0.936 mm. This is a geometric change on one fixed assisted
reset. The bound can remove a wrong-direction command and cannot
supply a missing goalward proposal. The result does not establish
native acquisition, recovery, generalization or a CPC advantage.
[Unassisted transport evidence](pick23-transport-20261109.md)

## Reconstruction and cost

The local study reused the fixed #451 acquisition recipe. It reconstructed
eight SGD warm-up updates on 18 Push17 TRAIN rows and 16 GGN updates on
the original Pick23 probe-training plus Push17 rehearsal packet.
Before native creation, the saved fit metrics, acquisition plan,
checkpoints, native and applied receipts, arrived events and metrics
matched. The private endpoint reached 104 updates and 18,320 examples.
The saved private arrays were unavailable for direct comparison.
Pick24 supplied stored scoring only. The original and recreated
source owners, legacy RNG and all 14 in-body pins passed at completion.

| Paid work | Observed |
| --- | ---: |
| Warm-up / private GGN updates | 8 / 16 |
| Total row exposures, including 288 replay | 720 |
| Gradients / rows | 40 / 1,296 |
| Dense solves / solver rows | 16 / 17,472 |
| Offline forwards / rows | 64 / 2,016 |
| Selected snapshots / copy bytes | 3,352 / 58,566,144 |
| Stored warm-up native32 conversions | 292 |
| Input opens / returned bytes | 11 / 605,746 |
| Native forwards / returned controls / physics steps | 50 / 50 / 250 |

The run made one construction and close, with no failed controller
physics and restored RNG. Constructor/reset physics are unmeasured.
There was no extra native scene, return wake, deployed update, fit
tuning or final evaluation. The permanent 288 replay exposures are in
the dedicated rehearsal ledger. The generic wake ledger has no
separately scheduled replay wake.

```powershell
.venv/Scripts/python.exe -B -m pytest -o addopts= -q -p no:cacheprovider --basetemp=D:/Dev/_Temp/circadian-455-fixtures tests/test_pick_cube_goal_bound.py artifacts/runs/pick23-goal-bound-native-20261109/test_study.py
& ./artifacts/runs/pick23-goal-bound-native-20261109/run-case.ps1
```

The 21 focused fixtures passed in 1.27 s (1.717 s host), with Ruff,
Windows/Linux mypy, PowerShell parse and diff checks passing. The sole
native run exited 0 with 24 host source pins checked before and after.
It used 9.543013277 s body, 9.94 s GNU and 12.4304266 s host, with
521,613,312 B sampled RSS, 515,732 KiB kernel RSS, 265,207 stage bytes
before host receipt and 325 B of nonfatal SAPIEN warning logs. Independent
POST used 4,197 B of compact summary/host/time receipts. All saved
native and probe results stay local. Full suite, clean clone, CI and
release checks were skipped.

Next use the exact admitted #410 complete TRAIN bank to measure
held Pick goal-X direction and native32 command support near the
existing 25 mm placement reference. Keep the Push group separate and
distinguish targets from executed history. Exclude probe/final traces
from training. This tests whether the original TRAIN data support
the corrective motion the frozen candidate omitted. The broader
requirements remain open in #18/#21/#23.
