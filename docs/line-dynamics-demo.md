# LineNavigation dynamics

The existing CPU line environment supplies real next-state transitions for an
affine dynamics baseline. The public representation contains normalized
position and goal. One model also takes the proposed left or right action.
Both models train on the same 12 transitions and fit once by least squares.

```powershell
python -m scripts.run_line_dynamics_demo --describe
python -m scripts.run_line_dynamics_demo --output line-dynamics.json
```

Training uses goals −2 and +2. The fixed development cases use separate goals
−1 and +1. Their one-step scores use each actual current observation. Their
open-loop scores roll forward the model's own predictions with the same action
sequence. The counterfactual check applies both legal actions to independent
environment owners starting at the same held-out public state. The report
retains their returned observations and each model's predicted separation.

Distances use two normalized coordinates. The workload records environment
constructions, actual step attempts and returns, fit calls and exposures, and
forecast counts. On a reported failure the output keeps the partial trace and
paid counters. It never applies a predicted observation back to a real
environment. The comparison uses a small deterministic CPU fixture with
explicit public coordinates. Learned visual representations, model-guided
control, circadian adaptation and reserved final evaluation are separate work.

## Fixed CPU result

| Predictor | Mean one-step error | Mean open-loop error | Same-state action separation |
|---|---:|---:|---:|
| Action-conditioned affine fit | 3.11e-16 | 3.98e-16 | 1.0 |
| Action-blind affine fit | 0.5 | 1.0 | 0.0 |

Actual left/right separation was 1.0 in normalized coordinates. Both fits used
the same 12 TRAIN rows, for 24 fit exposures in total. The case recorded 20
environment steps, 16 environment instances and 28 model forecasts. App time
was 0.125 seconds and sampled process peak RSS was 31,608,832 bytes.
[Fixed execution evidence](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/524#issuecomment-7392708315).
