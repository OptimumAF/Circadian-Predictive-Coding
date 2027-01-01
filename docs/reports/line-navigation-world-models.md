# Which LineNavigation controls are worth keeping?

**Keep the action-conditioned fit and the reversed-actuator failure case as
diagnostics.** In the ordinary simulator, choosing the legal move toward the
visible goal already solves all four development cases in ten steps. Under a
hidden command reversal, using the most recent observed motion recovers both
goals after one label. Use both rules as controls for further work.

This [R6.8 decision](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/758)
covers eight fixed CPU studies of position and goal in a deterministic
simulator. “Real” means the simulator actually returned a transition.
“Imagined” means a predictor supplied it. All goal results use development
resets. Reserved evaluation stays separate. The [command guide](../line-dynamics-demo.md)
and [integration receipt](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/18#issuecomment-7397528572)
identify the implementations on master through PR #580 at `428fa987`. That
fast-forward used the administrator exception for pending checks and review.

## Where a fitted predictor helped

- **Keep action sensitivity as a regression check.** Two affine predictors
  fit the same 12 transitions. The action input reproduced the observed
  left/right separation of 1.0 and held mean open-loop error to 3.98e−16.
  Dropping that input collapsed separation to zero and raised error to 1.0.
  With a two-step planner the conditioned model reached 4/4 goals in ten
  real steps and the blind model reached 2/4 in seventeen. Their total
  returns were 4.0 and 2.0 respectively. The blind planner exhausted the
  six-step allowance on both rightward goals.
- **Keep the short actor-critic as an accounting reference.** After a shared
  12-step model fit, an actor trained on 233 imagined transitions matched the
  actions of an actor trained on 233 additional simulator steps. Each learned
  arm used 96 updates and reached 4/4 in ten steps. The frozen actor reached
  2/4 in seventeen. The three-step training horizon, one seed and almost
  exact dynamics make the reduction in simulator training calls easy to
  inspect. Total compute and task success gains over the direct rule remain
  unproven. The goal reward and termination followed directly from position.
- **Keep model mismatch as a failure test.** In a separate run with reversed
  commands, the actor trained inside that model reached 2/4 goals. It predicted
  progress six times when the real transition failed to make progress. The
  [causal fallback](../line-dynamics-demo.md#when-the-model-reverses-the-actuator)
  reached 4/4 in twelve steps. The direct rule took ten. The unrestricted
  actor had the lowest mean position error of the three on its chosen actions.
  Use simulator outcomes alongside forecast error. Prefer the direct rule
  for this task. The fallback relied on the same public goal offset and cost
  two extra steps. The deliberately flawed predictor stayed fixed and the
  earlier fitted-model results were historical comparators.

## What happened when the actuator changed

The public-cue cases alternated A/B/A/B. A preserved the ordinary commands
and B reversed them. The hidden cases alternated A/B/A with a constant input.
Only delayed training transitions supplied the hidden direction. Each readout
used held-back goals without letting its outcomes update the learner.

| Mechanism | Observed comparison | Decision for this fixture |
| --- | --- | --- |
| Opposite-cue replay (#538) | Replay and repeating the current observation solved both goals under each cue from first B onward. Replay reduced the other cue's gain error at a switch and increased the active cue's error. | Retain the matched exposure control. Replay provided no goal-success advantage. |
| Active circadian gate (#540) | All four methods reached 16/16 goals each with a public cue. Backpropagation had the smallest gain error. Active gating increased error against the neutral gate on both cues at every endpoint. | Stop expanding the gate here. Correct initial directions left no recovery deficit. |
| One model per method with the cue hidden (#556) | All four methods dropped to 0/2 on each change. Both goals returned after four B labels and three A labels. The frozen control failed throughout B. | Keep the cue removal test and the last-arrived gain rule, which needed one label at each switch. |
| Two stored models per method (#562) | Choosing the model by the last observed sign restored both goals after one label at each switch and preserved the inactive model. This tied the earlier one-value rule. | Keep the inactive-state check. Defer the extra model storage for deployment. |

The single-model and routed comparisons used backpropagation, predictive
coding, neutral circadian predictive coding and active circadian predictive
coding. The routing rule learned the sign from delayed movement. It selected
the active model only after feedback. Neither control anticipates an unseen switch.

## Cost ledger

Each row links to the recorded result or PR summary. Counts cover all arms in the run.
Real steps include calibration and training on the left and development on
the right. Prediction work separates planning nodes, training calls and
development checks. RSS is sampled process memory in bytes.

| Evidence and integrated commit | Real steps before DEV / in DEV | Prediction work | Elapsed seconds | Peak RSS | Report bytes |
| --- | ---: | --- | ---: | ---: | ---: |
| [#524](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/524#issuecomment-7392708315) `a5cc4253` | 12 / 8 | 28 forecasts | 0.2274024 | 31,608,832 | 8,870 |
| [#536](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/536#issuecomment-7393949315) `ff05ef4d` | 12 / 27 | 42 + 74 planning nodes | 0.189 | 32,149,504 | 30,092 |
| [#538](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/538#issuecomment-7394113747) `e468727a` | 18 / 108 | 324 planner, 48 TRAIN, 48 direction | 0.143 | 23,564,288 | 119,661 |
| [#540](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/540#issuecomment-7394260044) `a4958532` | 16 / 128 | 384 planner, 64 TRAIN, 64 direction | 0.412 | 38,719,488 | 240,880 |
| [#548](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/548#issuecomment-7394958869) `210cd1c5` | 245 / 37 | 233 imagined TRAIN, 37 DEV | 0.234 | 36,605,952 | 64,720 |
| [#556](https://github.com/OptimumAF/Circadian-Predictive-Coding/pull/557) `e51e8131` | 24 / unknown | 324 planned episodes across six arms | unknown | unknown | unknown |
| [#562](https://github.com/OptimumAF/Circadian-Predictive-Coding/pull/563) `57458dec` | 24 / unknown | 216 planned episodes across four arms | unknown | unknown | unknown |
| [#575](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/575#issuecomment-7396988443) `ffc05906` | 0 / 39 | 242 imagined TRAIN, 39 DEV | 0.0200 | 36,167,680 | 49,545 |

The six rows with full receipts sum to 303 calibration and training steps,
347 development steps, 1,627 forecasts, about 1.225 seconds and 513,768
report bytes. The largest recorded peak was 38,719,488 bytes. These elapsed
times mix host timings and in-process timing for #575. They exclude setup
outside each timer, software checks and review. Peak RSS values describe
separate processes. The overall cost across eight studies remains incomplete.

- **Fits and updates.** #524 and #536 each fit two models on 12 shared rows.
  #548 fit one model on 12 rows before the two actor training arms. #575
  performed zero dynamics fits and 96 updates on a single actor shared across two
  evaluations. The direct heuristic needed no actor updates. All three
  evaluations recorded a prediction on each selected action.
- **Replay and learner state.** #538 used two calibration steps, 16 arrivals
  and 16 updates per learning arm with 32 rows each. Replay kept two entries
  and reused an older row 12 times. Its 324 planning calls include 24 rejected nodes.
  #540 used 16 updates and 32 rows per method including 12 replay rows.
  Backpropagation used 16 gradients. Each predictive coding variant used 64
  accepted inference steps and 80 energy evaluations. Both circadian variants
  made 16 chemical updates and 16 gate calls.
- **Missing costs.** [#556](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/556)
  and [#562](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/562)
  each used 24 updates and 48 current-only row exposures per learner across
  three phases. The routed study kept two models per method and reused the
  previous baselines. The planned episode counts follow from three phases ×
  nine readouts × two goals × the arm count. The reviewed public receipts lack
  exact development step and planner totals, timing, memory and report sizes.
  The 30-second, 256 MiB and 2 MiB ceilings per run are limits. Recover the
  original counters if available and preserve these gaps until verified.

## Boundary for expansion

Keep the coordinate fixtures as engineering controls. Stop pursuing additional
gating and routing variants on this fixture. A useful future comparison would
have to beat the simple causal rules on simulator outcomes while accounting
for storage and updates. These cases provide no evidence for a new native
model family, sleep consolidation or a final score.

The [visual studies](../vjepa2-local-features.md) remain separate. In
[#530](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/530#issuecomment-7393450214)
action conditioning lowered one-step latent error and raised mean recursive
error. [#552](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/552#issuecomment-7395351032)
completed four fits and stopped at a missing runtime dependency before any
fresh prediction. Its attempt is spent. This report leaves the visual, robot
and generation decisions and [G6](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/25)
open.
