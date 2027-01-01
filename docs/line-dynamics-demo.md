# LineNavigation dynamics

For the choice of controls, negative results and costs across all eight
coordinate studies, see the [LineNavigation evidence report](reports/line-navigation-world-models.md).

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

## Model-guided control

```powershell
python -m scripts.run_line_dynamics_demo --closed-loop --describe
python -m scripts.run_line_dynamics_demo --closed-loop --output line-control.json
```

The optional controller enumerates two imagined steps using the same
affine models and TRAIN transitions. The first action uses the real
state's legal action set. Predicted branches must keep a finite in-bounds
position and retain the initial goal. Plans rank by final goal distance,
then fewer actions and stable action order.

Only the first selected action is applied to the real simulator. The next
plan starts from the returned observation. Each of the four development
episodes uses a held-out goal and permits at most six real steps per
model. The report counts all predicted nodes, including rejected ones,
and records actual returns, misses, false one-step goal or progress
predictions, and the elapsed time for each plan. The software fixtures
include an overoptimistic model that predicts immediate success but
chooses a physically unproductive action. The matched CPU comparison
uses coordinates and a conventional planner. Learned latent policies
and Dreamer-style training are separate research stages.

### Observed closed-loop result

| Predictor | Reached goal | Real steps | Imagined forecasts | Mean selected one-step L2 |
| --- | ---: | ---: | ---: | ---: |
| Action-conditioned | 4/4 | 10 | 42 | 3.03e-16 |
| Action-blind | 2/4 | 17 | 74 | 0.50 |

The action-blind controller reached both leftward goals and exhausted
its six-step allowance on both rightward goals. The action-conditioned
controller reached every goal in the minimum two or three steps. The
two arms returned 4.0 and 2.0 respectively. No chosen step exhibited
false predicted progress or a false immediate goal in this deterministic
case. The separate overoptimistic software model exercises those
failure paths.

The fits used the same 12 TRAIN transitions. The full case recorded 20
real environment owners, 39 returned real steps, 116 returned forecasts
and zero rejected imagined nodes. Host time was 0.189 seconds and
sampled peak process RSS was 32,149,504 bytes. The 30,092-byte report
has SHA-256
`802e868e33d9ccc776601fe5a3c1c46ca30b9d2cce01fdba82022bde7a509975`.
[Fixed protocol and held-out cases](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/536#issuecomment-7393931005).

The planner above receives the goal with each observation. The proposed
[H8 circuit comparison](line-circuit-ablation.md) supplies the goal cue once
and asks how recurrent dynamics affect later choices. That ten-arm study
remains blocked pending G3, G4, an independent protocol freeze and authorization.

## Recurring actuator adaptation

```powershell
python -m scripts.run_line_dynamics_demo --actuator-replay --describe
python -m scripts.run_line_dynamics_demo --actuator-replay --output actuator-replay.json
```

A public binary setting selects the command mapping. Cue 0 uses the
original actuator. Cue 1 reverses the two command IDs while the real
LineNavigation mechanics and returned observations stay the same. The
actual environment supplies the currently legal commands.

All arms start from the same two cue-0 calibration steps. The two
learning arms then see 16 identical delayed TRAIN transitions over four
phases. Both fit a shared motion gain plus a public-cue residual, using
one mean squared-error gradient over two rows per update. The current
control repeats the new row. The replay arm uses its latest arrived
opposite-cue row if one exists, and repeats the current row otherwise.
At most one TRAIN row per cue is retained.

After each phase, the original two-step planner evaluates both cues on
held-out goal IDs. The report preserves actual single-step directions,
closed-loop goals and returns, and workload per arm. Evaluation outputs
are kept outside learning and replay. This is a matched conventional
control for future circadian adaptation work.

### Which two-step forecasts can be checked?

An actuator trial can plan *left, left* and then switch to *right* at
the next observation. That second observation tells us what happened
after *left, right*. Scoring the earlier forecast against it would credit
the wrong command sequence.

The [development trace reader](../src/app/line_control_forecast_audit.py)
accepts a caller-supplied complete public-cue replay or matched native
wake report. Call it on a dictionary already in memory or decoded from
JSON. It uses recorded outcomes and never steps an environment or fits a
model. The hidden and routed variants discard the required plan states.

```python
from src.app.line_control_forecast_audit import audit_actuator_forecasts

rows = audit_actuator_forecasts(report)
for row in rows:
    print(row["phase"], row["method"], row["cue"], row["active"])
    print(row["one_step"], row["two_step"], row["successes"], row["return_total"])
```

Each row covers both development goals for one method, phase and tested
cue. Active means the cue matches the current phase. Phases 2 and 3 revisit
the original settings. Each horizon reports the number of scored endpoints,
mean Euclidean error in normalized coordinates and false imagined goal count.
The second error compares the **original** endpoint to the observation
after both commands were executed in the same trial. With no eligible
observations the mean is `None` (JSON `null`).

Each real first step contributes to exactly one of four groups.

| Group | What happened |
| --- | --- |
| `short_plans` | The model predicted the goal after one command. |
| `two_step["count"]` | The next executed command matched the forecast suffix. |
| `replanned` | The next command changed. |
| `second_unexecuted` | The goal, a refused plan or the step limit prevented a second command. |

Report coverage with the errors. A policy that replans more frequently
may leave fewer comparable endpoints. Real returns and successes include
all trials, even a refusal before the first step. `no_plan` counts refused
decisions and `planning_ns` includes their time. Forecast attempts and
refused nodes include unchosen branches. The reader reconciles these with
the shared counters, counting two additional direction checks in the
development step total per row. TRAIN receipts and fitted state are outside
this audit. [Literal controls](../tests/test_line_control_forecast_audit.py)
check both report shapes. The existing scientific budgets and results stand.

### Observed recurring actuator result

| Endpoint | Frozen A/B goals | Current twice A/B goals | Replay A/B goals |
| --- | ---: | ---: | ---: |
| First A | 2/2, 0/2 | 2/2, 0/2 | 2/2, 0/2 |
| First B | 2/2, 0/2 | 2/2, 2/2 | 2/2, 2/2 |
| A return | 2/2, 0/2 | 2/2, 2/2 | 2/2, 2/2 |
| B return | 2/2, 0/2 | 2/2, 2/2 | 2/2, 2/2 |

Both learning arms acquired the B command direction and retained
A and B goal success. The replay arm showed no goal-success advantage.
Neither learning arm lost any acquired goal that could demonstrate
recovery. Gains reflect the continuous tradeoff. After the first B
phase, the current arm predicted +0.0625 and −0.875 for A and B, while
replay predicted +0.4478 and −0.2490. Replay reduced A magnitude error
and increased the contemporaneous B error. On return to A, replay's
B gain was closer to −1 while its A gain was farther from +1.

Both learning arms returned 16 gradient steps and 32 row exposures. Replay used
12 opposite-cue rows and kept two entries. The case recorded 114 real
environment owners, 126 real steps, 324 imagined forecasts with 24
refused nodes, and 48 each validation and prearrival TRAIN forecasts.
Host time was 0.143 seconds and peak sampled RSS was 23,564,288 bytes.
The 119,661-byte report has SHA-256
`3acd1963f630bf12bdb1446ccd428bc23f72a5793e4b5c02b150c23b4398fdf3`.
[Fixed protocol and matched dose](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/538#issuecomment-7394093497).

### Hidden actuator regime

```powershell
python -m scripts.run_line_dynamics_demo --hidden-actuator --describe
python -m scripts.run_line_dynamics_demo --hidden-actuator --output hidden-actuator.json
```

All four native learners receive one constant input. On each of three physical
phases they receive eight delayed TRAIN motion labels, each used twice in a
single update. The conventional last-arrived-gain rule sees those same
arrivals. The fixed frozen actor keeps its starting gain. Every readout uses
two held-back goals and includes the before-label state at each phase change.

All four learners initially reached both A goals. Reversing the commands
dropped success to zero before the first B label. Every learned arm recovered
both B goals after four labels. Returning to A dropped success to zero again
and all four learned arms recovered after three labels. The last-arrived rule
reached both goals after a single label at both changes. The frozen control
reached neither B goal. The comparison demonstrates the cost of unobserved
context changes under this fixed deterministic recipe. Active CPC provided no
improvement in arrivals to success.

### Reuse a retained actuator model after delayed feedback

```powershell
python -m scripts.run_line_dynamics_demo --routed-actuator --describe
python -m scripts.run_line_dynamics_demo --routed-actuator --output routed-actuator.json
```

Keep two native models per method. The sign of an arrived TRAIN transition
chooses the model for the next prediction and update. A phase change alone
never switches the active route. Each learner still sees the constant feature.
The old model's parameters, optimizer velocity and circadian state remain
unchanged while the other owner trains.

All native routed arms reached both goals after one label at each hidden
change. The previous one-owner reference needed four labels entering B and
three on return to A. The simple last-arrived-gain rule also needed one label.
The routed control shows retention in an inactive owner and reuse after
feedback confirms the return. It uses two native states per method and
provided no advantage over the simple rule on this fixed task.

### Native wake-gate comparison

```powershell
python -m scripts.run_line_dynamics_demo --actuator-cpc --describe
python -m scripts.run_line_dynamics_demo --actuator-cpc --output actuator-native.json
```

This mode uses the existing continuous BP, bare PC, neutral CPC, and
active CPC learners. All four start from the same cold 1→4→1
parameters and velocity and consume the same arrived replay rows.
Only the active gate can scale the hidden gradients. Neutral CPC
still records chemistry while its gates stay at one. The runner
checks exact PC and neutral parameter and velocity parity, native
update and exposure counts, wake state, and read-only development
at each completed phase.

The native mode records optimizer or inference work per returned
update. The same real action readback and control plans score the
predictions. The conventional pilot used a calibrated linear model,
so its scores remain a separate comparison.

#### Observed matched native result

| Family | Final predicted A gain | Final predicted B gain | Goals reached across the four endpoints |
| --- | ---: | ---: | ---: |
| BP | 0.803978 | −0.725465 | 16/16 |
| PC | 0.781125 | −0.695648 | 16/16 |
| Neutral CPC | 0.781125 | −0.695648 | 16/16 |
| Active CPC | 0.768456 | −0.680831 | 16/16 |

The observed gains were +1 for A and −1 for B. Every family already
predicted the correct direction at the first recorded arrival in each
cue. All scored directions and real goals were correct at every
endpoint, leaving acquisition from a deficit and recovery unobserved.
BP had lower magnitude error on both cues at every endpoint. Neutral
CPC matched bare PC parameters and velocity bit for bit throughout.
Active CPC retained measurable chemistry, with final gates spanning
0.833744–0.931554, and had higher magnitude error than neutral CPC on
both cues at every endpoint.

The four families completed 16 updates and 32 row exposures each,
including 12 replayed rows per arm. BP returned 16 gradient
evaluations. Each PC-family arm returned 64 accepted latent steps and
80 energy evaluations. Neutral and active CPC each recorded 16
chemistry updates and 16 gate applications. The simulator recorded
144 owners and 144 real steps, alongside 384 imagined forecasts and
64 forecasts each for TRAIN and development readouts. Host time was
0.412 seconds and sampled process peak RSS was 38,719,488 bytes.
The 240,880-byte report has SHA-256
`cf52166d51461e77969817bd6efcf49f980a87444b19c2fc82a505b60249dfa8`.
[Fixed protocol and matched physical work](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/540#issuecomment-7394228990).

## Learning a policy from imagined rollouts

The fixed coordinate-world-model reference trains a categorical actor and a
linear critic using short model trajectories. The conventional arm observes
real LineNavigation rewards and termination under the same reset distribution,
seed, horizon and update recipe. A third arm keeps its original zero weights.

```powershell
python -m scripts.run_line_dynamics_demo --imagined-actor --describe
python -m scripts.run_line_dynamics_demo --imagined-actor --output imagined-actor.json
```

The fitted world model sees 12 real TRAIN transitions with extreme goals. Both
learning arms use three-step trajectories, bootstrapped lambda returns and 96
actor-critic updates. Development uses four held-out reset pairs after both
policies are frozen. A single predicted transition per selected development
action is compared with the real return and never controls the action choice.

In the fixed CPU run, both learned policies reached all four development goals
in ten steps each. The frozen actor reached two goals in seventeen steps. The
imagined arm used 233 model transitions after the shared fit and the real arm
used 233 additional physical TRAIN steps. Both learned policies selected the
same development actions. Their mean one-step coordinate error was
3.03e-16, with zero false progress or goal flags. The prior two-step planner
also reached all four cases with ten real steps and used 42 model calls at
decision time. The learned actor uses its weights alone to choose actions.

This is a small coordinate-state reference for learning from imagined
trajectories. Its results cover one fixed simulator and seed with nearly exact
dynamics. The experiment exercises no learned visual representation,
consolidation, or final data. The procedure is inspired by the imagined
actor-critic updates in
[Hafner et al., Mastering diverse control tasks through world models](https://www.nature.com/articles/s41586-025-08744-2).

## When the model reverses the actuator

The [mismatch command](../scripts/run_line_model_mismatch.py) trains one actor
in a deliberately wrong simulator. It flips left and right, clips position to
the legal interval and keeps the goal fixed. To inspect the recipe without
training or stepping the simulator, use the first command. The second shows
the historical execution form. It starts training and requires a fresh output
path. The [fixed allowance](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/575)
has already been used.

```powershell
python -m scripts.run_line_model_mismatch --describe
# Historical only (spent): python -m scripts.run_line_model_mismatch --output line-mismatch.json
```

The actor learned from 242 imagined transitions and 96 updates, with no
simulator TRAIN steps or model fit. The two actor variants used the same frozen
weights and chose the same first action on each of four development resets.
The fallback compared the predicted position with the returned simulator
position after each step. Once the absolute difference exceeded 0.25 in
normalized coordinates, it chose legal moves toward the visible goal for the
rest of that episode. That switch happened after the first step on all four
resets, leaving eight fallback actions. The direct control used the goal
offset from the start.

| Decision rule | Goals reached | Simulator steps | Mean absolute position error |
| --- | ---: | ---: | ---: |
| Unrestricted actor | 2/4 | 17 | 0.794 |
| Actor with fallback | 4/4 | 12 | 0.875 |
| Direct goal direction | 4/4 | 10 | 0.900 |

All three arms logged the same faulty model's prediction for each action
they selected. The paths differed. The arm with the lowest mean
forecast error missed two goals and predicted progress six times when the
simulator showed none. No arm predicted a false immediate goal in 39 steps.
The direct rule reached every goal in two fewer steps than the fallback.
Keep it as the baseline for this observable task.

The [fixed result](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/575#issuecomment-7396988443)
records 0.0200 seconds elapsed, 36,167,680 bytes sampled peak RSS and a
49,545-byte report with SHA-256
`8e6ad38edc1ff799477f7d490b4a178b6512d6a7edea874700d74df09af0526b`.

### Check when the actor relinquished control

Pass the supplied development mapping to
[`audit_actor_fallback(development)`](../src/app/line_actor_fallback_audit.py).
It reads the unrestricted and causal fallback arms only. Each needs its own
work counters and the four ordered trial records. It reconstructs false goals,
false progress and actual successes from the selected transitions. A broken
chain, partial episode, changed actor prefix or inconsistent work raises
`ValueError` before returning any totals.

The first position error strictly above 0.25 becomes observable **after**
the action returns. The two actors must therefore agree through that action,
including its probabilities and prediction. A terminal trigger incurs zero
fallback actions. Otherwise, every subsequent action in the episode must use
the observed goal direction, even if the prediction error later vanishes.
`paired_actor_steps` counts shared decisions once for comparison. Charge each
arm separately for its own forecasts and simulator steps, including forecasts
during fallback. The two paths can diverge after the switch.

This check concerns timing and accounting. It accepts supplied forecasts
without running a model or verifying which model produced them. It excludes
training and the direct control. The scripted cases exercise the evaluator's
record format. The historical scores above come from the original receipt.
