# Actual MiniGrid cue/key/door game

Reserved E-blue/E-red contexts now use this same episode port with matching cues
and probe_train/probe_test roles. The original four benchmark layouts are unchanged.
See [full-width isolated probes](categorical-fresh-task-probes.md#full-minigrid-observations)
for separate episode, input, role and budget requirements.

This optional R4.2 game uses MiniGrid's native grid, objects, seven actions,
visibility and step clock. An initial colored ball indicates which of two keys
will unlock a neutral door. The cue disappears after the first action. The agent
must collect the matching key, unlock the door and enter the goal.

## Run

From the repository root, after installing `requirements-minigrid.txt`:

```powershell
.venv/Scripts/python.exe -m scripts.run_minigrid_key_door_demo --describe
.venv/Scripts/python.exe -m scripts.run_minigrid_key_door_demo
```

The fixed demo collects both blue/red cues in TRAIN sequence A/B/C_train/A,
then two separate final_test demonstrations in held-out layout D. It prints all
actual public observations, actions, returns, ending flags and costs as JSON.
The teacher is scripted; no model is trained, selected or promoted.
`--describe` constructs no environment and loads no optional native package.
No window, rendering, dataset, server or environment variable is required.

## Public observations and the teacher

The game emits the full public 7×7×3 image and direction, normalized
as in the [existing MiniGrid boundary](minigrid-memory.md). It has 148 coordinates, with
object/color/state divided by 10/5/2 before mapping to [-1,1]. A fixed mission
contains no key color. The demonstration collector retains raw pixels. The GRU study below retains action and reward traces.

The teacher receives only that normalized observation. A fresh controller reads
the visible ball, remembers its color and derives its navigation phase from the
public history. It finds an adjacent matching key, turns, picks it up, verifies
the publicly visible held key, turns back and approaches the door. It never
receives the layout, cue argument, seed, environment, report or private target.

**Why a neutral door:** a door colored to match the required key would disclose
the answer after the cue disappeared. This door remains grey in both tasks. Its
private lock checks the held key, then uses native door opening. A wrong-key
toggle ends with reward -1; no-key toggle is a valid blocked action. Correct goal
arrival uses MiniGrid's native shaped reward. The first action removes the ball
before the single native step; removal adds no hidden action or clock increment.
After identical first-action histories, opposite cues give identical current
inputs until an agent's choices change the visible world.

## Declared layouts and roles

| Context | Clockwise rotation | Key row | Keys swapped | Wall color |
|---|---:|---:|---|---|
| A | 0 | 3 | No | Grey |
| B | 1 | 4 | Yes | Blue |
| C_train | 2 | 3 | Yes | Red |
| D | 3 | 4 | No | Yellow |

The base map is 7×7; rotations transform the full scene and starting orientation.
Layouts are explicit, with no seed search. D requires final_test at this adapter;
the fixed demo collects all TRAIN episodes before constructing D episodes.
Role-preserving complete records use existing `DemonstrationEpisode`,
`episode_arrays` and `AttributionBatch` validation. Training records roundtrip the
existing replay codec; final/probe records remain refused by training replay.

One call executes one native action, including blocked moves and no-ops.
The limit is 16 native steps. Terminated and truncated flags remain separate;
timeouts never become complete demonstration records. The shared lifecycle keeps
unknown effects of throwing steps, permanent charges, detached records and
post-fault refusal from the accepted Memory adapter. Default Memory behavior and
base dependency requirements remain available unchanged.

## Files and safe extension

```text
src/core/minigrid_key_door.py          layouts and public-history teacher
src/infra/minigrid_key_door.py         actual environment and owned episode port
src/infra/minigrid_memory.py           shared private lifecycle, original Memory API
scripts/run_minigrid_key_door_demo.py  fixed bounded demonstration collection
tests/test_minigrid_key_door.py        independent contracts and actual episodes
```

Core has no environment import. Actual MiniGrid imports remain lazy in infra.
The shared lifecycle was extracted because two real tasks need the same ending,
role and failure handling; no new trainer or orchestration framework was added.
Next learner work should feed these complete TRAIN packets into the existing
stream/native ports and reserve final layout access until training is finished.
Use a fresh recurrent policy session per live episode and account for every
prediction, exposure, diagnostic and replay byte.

## Checks and limitations

```powershell
.venv/Scripts/python.exe -X utf8 -B artifacts/runs/r42-minigrid-cue-key-door-20261016/run_checks.py statics
.venv/Scripts/python.exe -X utf8 -B artifacts/runs/r42-minigrid-cue-key-door-20261016/run_checks.py focused
```

Actual tests require the optional pinned packages; pure teacher tests do not.
[Session evidence](../artifacts/runs/r42-minigrid-cue-key-door-20261016/RESULTS.md)
records observed outcomes, errors and costs. Scripted demonstrations establish
environment behavior and source compatibility, not learned acquisition, old-task
retention, recovery savings or held-out generalization. Those R4.2 requirements,
separately evaluated recurrent RL, and the full repository goal remain open.
Existing negative results establish no circadian advantage and remain unchanged.

This session: 370 focused cases passed with no skips, plus five-path lint/format/
Windows and Linux type checks. The sole fixed CLI case completed all ten episodes
in nine steps each (90 native steps), return0.49375 each. No model was updated.

## Reward control with remembered cue

In a fresh environment, install the locally built wheel with its MiniGrid extra.

```powershell
python -m pip install "circadian_predictive_coding-0.1.0.dev0-py3-none-any.whl[minigrid]"
circadian-cue-reward --describe
circadian-cue-reward --output cue-reward-report.json
```

The base wheel supports `circadian-cue-reward --describe` without loading MiniGrid.
Install the extra before running the native experiment. The checkout module remains
available for work from project source.

```sh
python -B -m scripts.run_minigrid_cue_reward --describe
python -B -m scripts.run_minigrid_cue_reward --output <new-report.json>
```

The two tables fit the same empirical returns from 12 teacher-collected TRAIN episodes on A, B and C_train. Six use the genuine public cue and six flip that cue only for the behavior teacher, which produces six observed wrong-key penalties. The learner always receives the genuine public observations. After fitting, each controller chooses from the seven native actions using its own table without teacher calls. One table uses the current observation alone. The other also remembers the initially visible cue.

The memoryless table succeeded in 3 of 6 fixed closed-loop probes. Its other three episodes ended at the wrong key, for a total return of −1.51875. The remembered-cue table succeeded in all 6 and returned 2.9625. It backed up 96 TRAIN transitions, the same as the memoryless table, and used 80 stored state keys versus 49. All 24 environments closed after 198 native steps. The two probe arms used 48 and 54 native policy calls respectively.

This result covers fixed known geometry with teacher-collected experience. It gives no measure of autonomous exploration, novel layout generalization, continual retention, or a neural recurrent policy. The one CPU execution took 0.7031 s host time and peaked at 61,595,648 sampled resident bytes. [Fixed protocol, costs and saved audit](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/590)

### Recall when the training room changes

Use the same command with `--recurring` to compare two policies that both
remember the first visible cue. One resets its return table at every stage.
The other carries forward the sums and visit counts for each state and action.
Neither replays old trajectories.

```sh
python -B -m scripts.run_minigrid_cue_reward --recurring --describe
python -B -m scripts.run_minigrid_cue_reward --recurring --output recurring-reward.json
```

Each stage supplies four new training episodes in one room. For each cue the
teacher plays once with the true cue and once with a flipped cue. Both learners
receive the same true observations and native rewards. Each updates once per
new transition, with discount 0.95. Then each frozen policy plays both cues in
all three rooms without a teacher. Probe rewards never enter the next update.

| Training stage | Reset table, successes | Cumulative table, successes | Stored state keys, reset / cumulative |
|---|---:|---:|---:|
| A | 2/6 | 2/6 | 26 / 26 |
| B | 2/6 | 4/6 | 28 / 54 |
| C_train | 2/6 | 6/6 | 26 / 80 |
| A again | 2/6 | 6/6 | 26 / 80 |

The difference came entirely from old rooms. The cumulative policy solved
10 of 10 old-room probes and the reset policy solved none. Immediately before
the return to A, their A scores were 2/2 and 0/2. After four new A training
episodes both scored 2/2. Both solved 8/8 in the current room and 0/6 in rooms
they had yet to train on. Every failed probe repeated the unknown-state
fallback action 6 until the 16-step limit.

Each policy updated from 128 training transitions. The cumulative policy
finished with 86 state-action pairs and earned 8.8875 total probe return in
258 actions. The reset policy finished with 28 pairs and earned 3.95 in 328
actions. The return to A repeated the original geometry and cue order. The
different seeds for training (17) and probes (23) leave the layouts unchanged.

This is a storage tradeoff on fixed rooms. It does not establish transfer to
new layouts, autonomous exploration or learned recurrent memory. The run
closed all 64 environments after 714 native steps. See the
[fixed protocol and execution record](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/599).

## Recurrent learning and transfer

Can a neural policy remember the hidden cue and use it when the keys move?
The [R4.2 development study](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/605)
compares a frozen GRU with the same network given a zero hidden state before
every action. Both start each episode from zero. The reset condition measures
dependence on recurrent state. A separately trained feedforward model could
behave differently.

From a checkout with the `native` and `minigrid` extras installed, use a new
report path for each run. The description needs only the base dependencies.

```powershell
python -B -m scripts.run_minigrid_recurrent_transfer --describe
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = '1'
python -B -m scripts.run_minigrid_recurrent_transfer --output transfer.json
```

The [policy](../src/adapters/minigrid_return_gru.py) sees 12 binary features
from each current public frame. These encode a visible blue or red ball, the
two key colors at four local positions (left, right, front and held), and a
closed or open door in front. This deliberately removes wall color and compass
direction. The ball disappears after the first action. Any information carried
from earlier frames must pass through the 32-unit GRU. A linear layer scores
all seven native actions.

The [runner](../scripts/run_minigrid_recurrent_transfer.py) collects four fresh
training episodes at each stop in A → B → C_train → A. For each cue a teacher
acts once on the true cue and once on the opposite cue. The learner receives
the actual observations, executed actions and native rewards in both cases.
For each step it computes the discounted return to go, `G[t] = r[t] + 0.95 G[t+1]`.
It minimizes cross entropy weighted by `exp(4 G[t])`, divided by the sum of
weights across all real steps. Padding has zero weight. Both positive and
negative trajectories contribute. This is offline reward-weighted imitation.

After each collection, Adam takes 96 full-batch updates at learning rate 0.01
on all training episodes collected so far. Parameters and optimizer state
persist. Greedy probes use both cues in all three rooms after each fit. A
room counts as current first, then as old if trained previously, otherwise
as unseen. E and F appear only in the last probe block. Neither determines
training, stopping or model selection. Both are established development
fixtures. The final evaluation layout D remains sealed.

E rotates A and changes the wall color. Its relevant features match A by
design. F moves the key branch one row closer to the door, requiring a
longer wait before the turn. Success means a positive native episode return.
The JSON records the actions, rewards, termination flags, weight digests,
optimizer and environment counts, elapsed time and sampled process RSS.

### What transferred in the fixed run

The GRU solved every current and previously trained room with rehearsal.
Moving the keys exposed a timing failure that the visual change did not.
The numbers below are **successes / episodes** and sums of raw episode
returns. Each column pair uses the same weights at each stage.

| Probe group | GRU successes | GRU return | Reset successes | Reset return |
|---|---:|---:|---:|---:|
| Current room | 8/8 | 3.9500 | 0/8 | 0 |
| Previously trained room | 10/10 | 4.9375 | 0/10 | 0 |
| Room before training | 0/6 | 0 | 0/6 | 0 |
| E, rotated and recolored | 2/2 | 0.9875 | 0/2 | 0 |
| F, moved key branch | 1/2 | 0.4375 | 0/2 | 0 |
| Total | 21/28 | 10.3125 | 0/28 | 0 |

Across A, B and C_train the GRU progressed from 2/6 to 4/6 to 6/6 and
remained at 6/6 on returning to A. The final A and E action sequences
were identical for each cue. In F the red-cue policy advanced three
times before turning right and reached the goal in ten actions. With
the blue cue it turned left after just two advances, never attempted
pickup and timed out at step 16. All 28 reset probes timed out. The
reset policy also failed to turn back after pickup, so the ablation
does not isolate cue memory from navigation phase.

The single CPU run used model seed 61, training seed 17 and probe seed 23.
The 4,647 parameters were updated 384 times. Replaying the growing batches
of 32, 64, 96 and 128 training steps exposed the network to 30,720 real
step positions. All 72 environments closed. The teacher took 128 actions,
the GRU took 302 and the reset control took 448. Elapsed study time was
5.34 seconds and peak sampled process RSS was 326,819,840 bytes.

These repeated deterministic probes show dependence on recurrent state and
partial transfer under this representation. They cannot establish retention
without replay, robust layout generalization, independent exploration or a
circadian learning advantage. The [execution record and report checksum](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/605#issuecomment-8214338418)
cover the single run. No retries or model selection followed.

### Separating cue choice from turn timing

The [follow-up study](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/609)
asks two different questions. Can the network choose the right key if it
arrives at the branch? Can it reach that branch and finish without help?

The [timing policy](../src/adapters/minigrid_cue_timing.py) compares ordinary
inference with a rule for consecutive blank inputs. Here “blank” means that
all 12 local features are zero. The full images can still differ. On the
second and later blank inputs, the policy repeats its previous prediction and
keeps the GRU state unchanged. Physics still advances once per action. This
rule uses neither room identity nor distance to the keys.

The [runner](../scripts/run_minigrid_cue_timing.py) fits one network on the
same A → B → C_train → A training schedule. It freezes the final weights
before these two evaluations.

- **Unassisted transfer** uses both timing rules and both cues in A, B,
  C_train, E and F. The controller makes every decision.
- **Guided cue choice** uses A, B, C_train and F. The runner enforces forward
  motion until both keys are visible on the left and right. At that instant
  the policy takes control. Each approach is paired with another in which
  only the first ball color shown to the policy is flipped. The actual lock
  stays unchanged. The runner checks that every post-cue public frame up to
  and including the branch matches across all four conditions. The expected
  direction comes from the key colors at the branch. Following the flipped
  cue can therefore score a correct cue choice and a wrong-key penalty in
  the same episode.

The optional dependencies and one-thread settings are the same as above.
The description is safe to inspect without starting an experiment.

```powershell
python -B -m scripts.run_minigrid_cue_timing --describe
python -B -m scripts.run_minigrid_cue_timing --output timing.json
```

#### Paired result

**The original GRU could use the blue cue at the moved branch. It turned
before reaching it.** When the guide replaced the early left turn with one
forward step, the ordinary GRU then chose left, picked up the blue key and
finished. Showing it a red cue on the same blue-lock approach made it choose
right and receive the wrong-key penalty.

| Unassisted probes | Ordinary successes | Repeat-blank successes | Ordinary return | Repeat-blank return |
|---|---:|---:|---:|---:|
| A, B and C_train | 6/6 | 6/6 | 2.9625 | 2.9625 |
| E, visual change | 2/2 | 2/2 | 0.9875 | 0.9875 |
| F, moved branch | 1/2 | 2/2 | 0.4375 | 0.8750 |
| Total | 9/10 | 10/10 | 4.3875 | 4.8250 |

On blue F, repeating the last forward action on the second blank input let
the agent reach the keys without help. It finished in ten steps instead of
timing out at sixteen. The other nine unassisted action sequences stayed
identical. The two policies took 98 and 92 unassisted actions respectively.

| Guided diagnostic | Ordinary | Repeat blank |
|---|---:|---:|
| Turn matched the supplied cue | 16/16 | 16/16 |
| True cue, reached goal | 8/8 | 8/8 |
| Flipped cue, wrong-key penalty | 8/8 | 8/8 |
| Forward moves that overrode a different proposal | 2 | 0 |

The fresh fit matched all four earlier weight digests. The training traces
and final ordinary probes also matched the earlier run. The 68 episodes
closed after 582 native steps, including 128 teacher actions and 454 policy
decisions. Six repeats reduced GRU calls to 448. The run took 3.19 seconds
with a sampled peak of 326,004,736 resident bytes. See the
[execution record and checksum](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/609#issuecomment-8214711843).

This is a hand-designed inference rule motivated by a known failure. The
gain is one recovered episode on a familiar development layout. The rule
could repeat a poor decision when local features omit a relevant change.
These probes leave generalization to new geometries and learning the timing
rule itself open. Final layout D was never played.

### Learning when to turn from varied training layouts

Can a GRU wait for the keys without a rule that repeats an action? The
[spacing study](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/611)
changes the **training room** and keeps the inference code identical. Every
probe starts with zero recurrent state. The GRU sees one public observation
per step and selects the highest-scoring action. There is no guide, action
mask, external cue memory or repeated-action shortcut. The runner measures
the turn and pickup after the episode has closed.

Both groups learn from A, B and C_train, followed by one longer room. In
that last room the starting row is 6, the door is on row 1, and the blue
key is on the left. Only the row containing the two keys changes. The
control turns after two forward moves, a distance it has already seen.
The varied group has to wait four moves. This lengthens the approach
and shortens the remaining walk after pickup by the same amount. The
comparison therefore tests the whole change in key position.

| Layout | Role | Forward moves to the keys | Blue key |
|---|---|---:|---|
| short_train | Control training | 2 | Left |
| long_train | Varied training | 4 | Left |
| F | Previous development probe | 3 | Left |
| middle_probe | New development probe | 3 | Right |
| far_probe | New development probe | 5 | Left |
| far_swapped_probe | New development probe | 5 | Right |

The extended rooms are seven cells wide and eight or nine cells long.
The public view stays 7×7. The original rooms keep their existing geometry.
Each group supplies 16 training episodes to three GRUs initialized with seeds
61, 62 and 63. Paired models start with identical weights. The runner checks
that the first three fits match and that the two training sets have matching
episode lengths and rewards. Each model takes 384 cumulative replay updates
before any model enters a probe. All probes use both cue colors, seed 23 and
the original 16-step limit. Final room D stays sealed.

With the same optional dependencies and one-thread settings, inspect the
[runner](../scripts/run_minigrid_spacing.py) or use a fresh path for a
separate run.

```powershell
python -B -m scripts.run_minigrid_spacing --describe
python -B -m scripts.run_minigrid_spacing --output spacing.json
```

#### Results with ordinary inference

**Varied training improved success at the unseen three-move spacing from
5/12 to 11/12.** At five moves, beyond either group's training range,
success rose from 0/12 to 8/12. The varied group turned on the first frame
with both keys alongside the agent in all 24 delayed probes. The control
did so in eight.

| Probe group | Control successes | Varied successes | Control return | Varied return |
|---|---:|---:|---:|---:|
| A, B and C_train | 18/18 | 18/18 | 8.8875 | 8.8875 |
| E, visual change | 6/6 | 6/6 | 2.9625 | 2.9625 |
| Three moves, F and middle_probe | 5/12 | 11/12 | 1.1875 | 4.1500 |
| Five moves, both key orders | 0/12 | 8/12 | 0.0000 | 0.0500 |
| All unassisted episodes | 29/48 | 43/48 | 13.0375 | 16.0500 |

The table uses summed native return. Each seed faced four episodes at each
new distance. Comparing the same cue, layout and initialization, 14 failures
became successes and no successes became failures.

| Seed | Three moves, control → varied | Five moves, control → varied |
|---|---:|---:|
| 61 | 1/4 → 3/4 | 0/4 → 3/4 |
| 62 | 1/4 → 4/4 | 0/4 → 3/4 |
| 63 | 3/4 → 4/4 | 0/4 → 2/4 |

**Choosing the correct side was the remaining problem.** The varied models
solved all six F episodes and five of six in middle_probe. At five moves
they solved all six with blue on the left and only two of six with blue on
the right. All five failures began with an on-time turn toward the wrong
key. Four ended with a wrong-key penalty and one timed out. At five moves
the eight successes earned 3.05 in total, almost entirely offset by three
penalties of −1.

These are paired observations on deterministic development rooms and three
initializations. The study shows that changing training spacing can improve
turn timing with ordinary inference. It does not establish a general
navigation strategy or reliable cue use across key orders.

All 128 episodes closed. The run used 264 teacher actions and 1,021 model
actions, 2,304 optimizer updates, 7.28 seconds and 327,049,216 bytes of
peak sampled process RSS. Each model processed 31,104 real training step
positions including replay. See the [execution record and report checksum](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/611#issuecomment-8226742205).

### Choosing a key when the colors trade places

In the varied curriculum, every four-move training approach ended with
blue on the left. Could a GRU learn both key orders at every distance
without losing the timing it had learned?

The [paired study](../scripts/run_minigrid_key_balance.py) shares 16 live
demonstrations across both groups. The control repeats the varied curriculum
above. For the balanced group, every second training update exchanges blue
and red throughout each sequence. A blue cue with blue on the left becomes
a red cue with red on the left. The same exchange applies to keys in front
of the agent and in its hand. This preserves the correct side, the actions,
the rewards and the point at which the agent must turn. Both models in
each pair start from the same weights and process 31,104 training positions
across 384 updates. The balanced model sees half in each color assignment.

All six models finish fitting before evaluation. Each takes one greedy
action per frame with its own recurrent state, reset between episodes.
Color exchange is off. There is no timing rule or other action override.
Only after the episode closes does the runner check two questions.

1. Did the first turn occur on the first frame with keys on both sides?
2. Did that turn also point toward the key matching the initial cue?

The primary comparison counts turns meeting both conditions on swapped
three- and five-move approaches. Timing is checked separately across
both key orders at those distances. Two new probe-only rooms extend
the approach to six moves, with blue on the left in `six_probe` and on
the right in `six_swapped_probe`. They share yellow walls, a 7×10 room,
a 7×7 public view and the same 16-step limit. D remains sealed.

With the optional dependencies and single-thread settings above, inspect
the protocol or choose a fresh path for a separate run.

```powershell
python -B -m scripts.run_minigrid_key_balance --describe
python -B -m scripts.run_minigrid_key_balance --output balance.json
```

#### Paired results

**Correct first turns in the swapped three- and five-move rooms rose
from 7/12 to 10/12.** Both groups turned on time in all 24 delayed
episodes. The gain came at five moves, where success rose from 2/6
to 5/6. At three moves, one recovery and one regression left the score
unchanged. In the new six-move rooms, success rose from 7/12 to 12/12.

Every correct on-time turn led to success, and every failure began with
a turn toward the wrong key. Returns below are sums of native rewards.

| Probe | Control successes | Balanced successes | Control return | Balanced return |
|---|---:|---:|---:|---:|
| A, B and C_train | 18/18 | 18/18 | 8.88750 | 8.88750 |
| E, visual change | 6/6 | 6/6 | 2.96250 | 2.96250 |
| Three moves, blue left | 6/6 | 6/6 | 2.96250 | 2.96250 |
| Three moves, blue right | 5/6 | 5/6 | 1.18750 | 1.18750 |
| Five moves, blue left | 6/6 | 6/6 | 2.28750 | 2.28750 |
| Five moves, blue right | 2/6 | 5/6 | −2.23750 | 0.90625 |
| Six moves, blue left | 5/6 | 6/6 | 0.62500 | 1.95000 |
| Six moves, blue right | 2/6 | 6/6 | −2.35000 | 1.95000 |
| All probes | 50/60 | 58/60 | 14.32500 | 23.09375 |

The control reproduced all 16 training records, all 12 stage fits
including their weight digests, and all 48 previous probe trajectories
from the varied group. The two additional rooms were scored separately.

| Seed | Swapped three and five, control → balanced | Both orders at six, control → balanced |
|---|---:|---:|
| 61 | 2/4 → 4/4 | 3/4 → 4/4 |
| 62 | 3/4 → 2/4 | 3/4 → 4/4 |
| 63 | 2/4 → 4/4 | 1/4 → 4/4 |

On the 12 primary probes, the control turned left seven times and right
five times. Balanced models turned left four times and right eight times.
Correct blue choices rose from 3/6 to 6/6. Correct red choices stayed at
4/6, but the two misses changed. Seed 62 turned right for **both** cues
at both distances, losing two red episodes the control had solved. Seeds
61 and 63 solved both cues at both distances. Overall, both cues were
solved in 4/6 seed–room pairs, up from 2/6. Five individual failures
became successes and two successes became failures. Four wrong-key
penalties and one timeout became two penalties and no timeouts. The
summed return on those 12 probes rose from −1.05 to 2.09375.

The six-move result covers just two deterministic development rooms
and three initializations. Seed 62's shorter-distance errors show why
perfect performance at one new distance leaves reliable cue use open.

All 136 episodes closed. The run used 132 teacher actions, 599 control
actions, 602 balanced actions and 2,304 updates in 9.90 seconds, with a
peak sampled process RSS of 327,704,576 bytes. See the
[execution record and report checksum](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/615#issuecomment-8228248818).

### Do both cues work across initializations?

An agent that always turns right can choose correctly on half the cues
and still turn on time every time. The [reliability study](../scripts/run_minigrid_key_reliability.py)
therefore scores a room for a given seed only if **both** cue colors
produce a first turn toward the matching key on the first frame with
both keys alongside the agent. The primary result covers 12 fresh seeds
(64–75) in the three swapped rooms at three, five and six moves. That
gives 36 pairs. Timing has its own denominator of 144 episodes across
both key orders. Seeds 61–63 form a separate replication group.

#### What changed in the network

The control uses the balanced GRU above. The second model keeps a running
sum of all 12 public input features from previous steps. It multiplies
each running total by each current feature, producing 144 values. A
learned linear layer maps those values to seven action scores. The model
multiplies the scores by four and adds them to its GRU logits before
selecting the highest-scoring action. The gain was fixed before the run
to give sparse feature combinations more influence early in training.

This gives the model a direct way to associate an earlier observation
with a later one, even across a long stretch of blank frames. The layer
starts at zero and learns from the same return-weighted demonstrations.
No feature or action is singled out. The cost is 1,008 extra weights
(5,655 versus 4,647) and 12 extra running totals per episode. The GRU
state and running totals reset together. Neither model gets a turn signal,
a distance, a layout identifier or teacher guidance during evaluation.

The 15 pairs start with matching GRU and action-head weights. All 30
models share the same 16 training episodes and alternating color schedule,
with 384 Adam updates and 31,104 training positions each. All training
finishes before the first probe. Each frozen model plays both cues in
the same ten development rooms as above. D stays sealed.

With the same dependencies and single-thread settings, inspect the
schedule or use a fresh output path for a separate run.

```powershell
python -B -m scripts.run_minigrid_key_reliability --describe
python -B -m scripts.run_minigrid_key_reliability --output reliability.json
```

#### Results on the 12 fresh seeds

**All 12 models with the association layer chose correctly for both cues
at every swapped distance.** The control did so for 10 of 12 seeds. Both
groups turned on time in all 144 delayed episodes. The association models
also completed all 240 episodes, up from 231 for the control.

| Swapped approach | Both cues correct, control → association | Blue correct | Red correct |
|---|---:|---:|---:|
| Three moves | 12/12 → 12/12 | 12/12 → 12/12 | 12/12 → 12/12 |
| Five moves | 11/12 → 12/12 | 12/12 → 12/12 | 11/12 → 12/12 |
| Six moves | 11/12 → 12/12 | 11/12 → 12/12 | 12/12 → 12/12 |
| All three | 34/36 → 36/36 | 35/36 → 36/36 | 35/36 → 36/36 |

The two first-turn errors were a blue cue after six moves for seed 71
and a red cue after five moves for seed 72. The other seven control
failures happened **after a correct choice**. In each, seed 71 picked
up the red key, turned again in the same direction instead of turning
back toward the door, and kept trying to move forward. All nine failures
were timeouts. The association models recovered all nine and repeated
the control's actions exactly on its 231 successes.

| Probe | Control successes | Association successes | Control return | Association return |
|---|---:|---:|---:|---:|
| A, B and C_train | 71/72 | 72/72 | 35.05625 | 35.55000 |
| E, visual change | 23/24 | 24/24 | 11.35625 | 11.85000 |
| Three moves, blue left | 23/24 | 24/24 | 11.35625 | 11.85000 |
| Three moves, blue right | 24/24 | 24/24 | 10.50000 | 10.50000 |
| Five moves, blue left | 23/24 | 24/24 | 8.76875 | 9.15000 |
| Five moves, blue right | 22/24 | 24/24 | 8.38750 | 9.15000 |
| Six moves, blue left | 23/24 | 24/24 | 7.47500 | 7.80000 |
| Six moves, blue right | 22/24 | 24/24 | 7.15000 | 7.80000 |
| All fresh probes | 231/240 | 240/240 | 100.05000 | 103.65000 |

Returns are sums of native rewards. Seeds 64–70 and 73–75 solved all
20 episodes in both groups. Seed 71 improved from 12/20 to 20/20 and
seed 72 from 19/20 to 20/20.

#### Replication and limits

For seeds 61–63 the control exactly reproduced the earlier balanced
model's 16 training records, 12 stage fits and 60 probe records. The
association layer recovered both red-cue misses for seed 62. Success
rose from 58/60 to 60/60 and summed return from 23.09375 to 25.91250.
Both groups turned on time in 36/36 delayed episodes.

The fresh comparison varied model initialization in ten deterministic
development rooms. Only two fresh seeds accounted for every gain.
The association layer changes both model capacity and how prior features
are retained, so this comparison cannot separate their contributions.
Reliability on unfamiliar room geometry and longer delays remains open.

The run closed 616 episodes and used 132 teacher actions, 3,074 control
actions and 3,030 association actions. The 11,520 updates and live
episodes took 29.66 seconds with 331,345,920 bytes peak sampled process
RSS. See the [execution record and checksum](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/618#issuecomment-8228797428).

### Changing the route with a parameter-matched control

The [transfer study](../scripts/run_minigrid_matched_transfer.py) asks
two separate questions. Can the agent wait longer for the keys? Can it
find the goal when the route after pickup changes?

Both models start each seed with identical weights. Each has a 32-unit
GRU, a seven-action head and a second learned map from 144 products to
seven action scores. That map starts at zero, uses the same gain of four
and trains with the rest of the network. Both have **5,655 trainable
parameters**. The difference is what the model multiplies by the 12
current features.

- The GRU control uses the first 12 coordinates of the previous recurrent
  state. Gradients from the extra map reach the earlier GRU steps.
- The association model uses the 12 running totals of previous input
  features from the preceding study. It carries 44 values between actions
  compared with 32 for the control. The comparison matches parameter
  count while leaving that difference in memory intact.

Seeds 64–75 repeat the same shared training set and color schedule as
above. Each model gets 384 updates on 31,104 training positions. All 24
models finish training before evaluation. Every action is the model's
greedy prediction, with no external timing or navigation rule.

#### Routes and measures

Each transfer condition covers both key orders and both cues for each
seed, giving 48 episodes and 24 pairs of cues. The five-move reference
is the previous wide room with keys one step from the door. The seven-
and nine-move rooms change only the approach length.

In the narrow rooms the keys sit in side alcoves along a one-cell-wide
passage. After pickup the agent has to walk three steps forward to face
the door. These rooms change both width and the distance after pickup.
The seven-move version requires all 16 actions. A positive return on the
last action counts as a success even when MiniGrid also sets the time
limit flag.

The last three rooms have the same five-move approach and keys on row
three. Only the door and goal move. After returning to its initial
heading and advancing one step, the agent can unlock the centered door.
For either shifted door it can turn toward the door's column, move one
cell sideways, turn back, unlock and proceed. That route takes 15 actions.

The runner counts a timely turn on the first frame with keys alongside
the agent. A cue pair passes when both first turns are timely and point
to the correct key. Realignment means the first action while holding
a key turns the agent back to its original heading. These measurements
use closed episodes. The runner also records the 12 binary inputs at
each step so different physical layouts can be compared from the
network's perspective.

With the same optional dependencies and single-thread settings, inspect
the protocol or use a fresh path for a separate measurement.

```powershell
python -B -m scripts.run_minigrid_matched_transfer --describe
python -B -m scripts.run_minigrid_matched_transfer --output matched.json
```

#### Transfer results

**Both models handled longer approaches and narrow passages. Neither
reached a shifted exit.** At nine moves the association model solved
48/48 episodes and the control solved 46/48. The only differences
between the two models' action sequences were two red cues for seed 73,
one in each key order. The control took the blue key and received a
penalty of −1 each time. No association-model success came at the
expense of a control success.

| Condition | Control successes | Association successes | Control return | Association return |
|---|---:|---:|---:|---:|
| A, B and C_train | 72/72 | 72/72 | 35.5500 | 35.5500 |
| E, visual change | 24/24 | 24/24 | 11.8500 | 11.8500 |
| Wide, five moves (reference) | 48/48 | 48/48 | 18.3000 | 18.3000 |
| Wide, seven moves | 48/48 | 48/48 | 12.9000 | 12.9000 |
| Wide, nine moves | 46/48 | 48/48 | 5.1875 | 7.5000 |
| Alcoves, five moves | 48/48 | 48/48 | 10.2000 | 10.2000 |
| Alcoves, seven moves | 48/48 | 48/48 | 4.8000 | 4.8000 |
| Centered exit | 48/48 | 48/48 | 15.6000 | 15.6000 |
| Left exit | 0/48 | 0/48 | 0.0000 | 0.0000 |
| Right exit | 0/48 | 0/48 | 0.0000 | 0.0000 |
| All episodes | 382/480 | 384/480 | 114.3875 | 116.7000 |

Returns are sums of native rewards. Both models made the first turn on
time, picked up a key and immediately regained their original heading in
480/480 episodes. At nine moves the control chose correctly for both
cues in 22/24 seed and key-order pairs and the association model in
24/24. Both scored 24/24 pairs in every other transfer condition. In
the seven-move alcoves all 48 successes per model came on action 16,
with both termination and truncation flags set.

#### Why shifted exits failed

Both models made the correct choice and turned back toward the end of
the corridor in **all 96 shifted-exit episodes per model**. In the
centered room the next forward step brought the door directly in front
of the agent. It unlocked the door and walked through. When the door
was one column to either side, the agent tried to walk forward into the
wall seven times until it timed out.

The encoder reports a door only immediately ahead. It omits side doors
and walls. For each model, all 48 matched left/right pairs produced
identical sequences of 12 binary features and identical actions. This
is a limitation of the inputs along the observed paths. An agent that
actively looked around could receive different observations. Neither
model trained on such a route.

The association model solved 32/40 episodes for each seed. The control
also solved 32/40 except for seed 73, which solved 30/40. The two
additional successes on one seed give little evidence of a general
advantage over the matched control. The clearest transfer boundary is
the change from walking straight ahead to finding an off-center door.

The association model reproduced the prior study's 16 training records,
48 stage fits and 144 overlapping recall and reference trajectories.
All 976 episodes closed. The run used 132 teacher actions, 6,284 control
actions, 6,288 association actions and 9,216 updates. It took 27.96
seconds with 332,922,880 bytes peak sampled process RSS. See the
[execution record and report checksum](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/621#issuecomment-8229527825).
Final room D remained sealed.

### Learning where to turn at the end wall

The [shifted-exit study](../scripts/run_minigrid_exit_vision.py) tests
whether the agent can use the visible door to choose its route after
collecting the key. The previous encoder reported a door only when it
was directly in front of the agent. The new encoder adds five binary
observations from the same public 7×7 image.

- Is there a wall immediately ahead?
- Is a closed door immediately beside the agent, on the left or right?
- Is a closed door somewhere to the left or right on the row one step
  ahead?

The last two questions give one bit for each side. Pooling over each
half-row preserves the door's bearing when it is farther from the center.
The observations do not include the room name, the required key, the
agent's position or a turn instruction.

#### Training and controls

For seeds 64–75 the runner first reproduces the association policy above.
It then freezes that policy and trains two small networks to add scores
to its seven action logits. Each network has a 17-input layer, 32 ReLU
units and a zero-initialized output layer, with no biases. Both start
from identical parameters. The control receives the original 12 features
and five zeros. The other receives all 17 features. Each network has 768
weights, of which 160 input weights are inactive in the masked control.
Freezing the recurrent policy preserves its state update but the new
scores can still change any action, so we measure cue choice and timing
again.

A teacher uses public pixels to demonstrate one-cell shifts to either
side after two or four approach moves. Both key orders and both cues
are represented. The two networks learn from the same 16 successful
shifted demonstrations plus the eight successful centered examples from
the original training set. Each takes 192 full-batch Adam updates at
learning rate 0.03 on the cross-entropy of the combined logits. The
teacher is absent throughout evaluation. Every step uses the greedy
action from the combined network.

The 64 probes per model include all 40 earlier cases. New probes cover
one-cell shifts after six moves and two-cell shifts after three or five
moves. Each additional condition has two exit directions, two key orders
and two cues. The wider offsets never appear in training. Positive
returns on step 16 count even when the episode also reaches its time
limit. D remains sealed.

With the optional dependencies and single-thread settings above, inspect
the schedule or use a new output path for a separate measurement.

```powershell
python -B -m scripts.run_minigrid_exit_vision --describe
python -B -m scripts.run_minigrid_exit_vision --output vision.json
```

#### Results with the additional visual features

**The richer model solved all 384 shifted exits and repeated the earlier
policy's actions exactly on all 384 centered episodes.** It learned from
one-cell shifts and completed every two-cell shift without a demonstration
at that width. Each of the 12 seeds solved 64/64 episodes. The masked
control solved 22/64 per seed.

| Condition | Masked successes | Rich successes | Masked return | Rich return |
|---|---:|---:|---:|---:|
| A, B and C_train | 48/72 | 72/72 | 23.70 | 35.55 |
| E, visual change | 24/24 | 24/24 | 11.85 | 11.85 |
| Wide, five moves | 48/48 | 48/48 | 18.30 | 18.30 |
| Wide, seven moves | 48/48 | 48/48 | 12.90 | 12.90 |
| Wide, nine moves | 48/48 | 48/48 | 7.50 | 7.50 |
| Alcoves, five moves | 0/48 | 48/48 | 0.00 | 10.20 |
| Alcoves, seven moves | 0/48 | 48/48 | 0.00 | 4.80 |
| Centered exit, five moves | 48/48 | 48/48 | 15.60 | 15.60 |
| One left, five moves | 0/48 | 48/48 | 0.00 | 7.50 |
| One right, five moves | 0/48 | 48/48 | 0.00 | 7.50 |
| One either way, six moves | 0/96 | 96/96 | 0.00 | 9.60 |
| Two either way, three moves | 0/96 | 96/96 | 0.00 | 20.40 |
| Two either way, five moves | 0/96 | 96/96 | 0.00 | 9.60 |
| All episodes | 264/768 | 768/768 | 89.85 | 171.30 |

Returns are sums of native rewards. Both groups turned on the first
frame with keys alongside the agent, chose the matching key, picked it
up and immediately regained the initial heading in all 768 episodes.
Both cues were correct in all 384 pairs per model group. The entire
success difference appeared during navigation after pickup.

For all 192 pairs that differed only in whether the door was shifted
left or right, the masked model received identical encoded observations
and took identical actions. With the five additional bits the streams
differed in every pair. The richer model turned toward the door, moved
one or two cells sideways, faced the door and unlocked it. The masked
model timed out on all 384 shifted cases and also turned prematurely on
the 24 B episodes and 96 alcove episodes. Across the full comparison
504 failures became successes and no successes were lost.

Of the richer model's successes, 240 came on the final permitted action.
These were the seven-move alcoves, the six-move approaches with a one-cell
shift and the five-move approaches with a two-cell shift. The routes
left no spare step for correcting an error.

The comparison tests the five observations together in deterministic
rooms with one visible exit. It does not identify which individual bits
are necessary or establish transfer to hidden doors, obstacles or multiple
possible exits. The recurrent weights stayed fixed, but the masked
control's losses show why freezing alone cannot guarantee retention.

The 16 original training records and all 48 base fits matched the
previous study. Each action head trained on 290 positions per update.
All 1,568 episodes closed. The run used 348 teacher actions, 11,160
masked actions, 10,608 rich actions and 9,216 optimizer updates in 30.97
seconds. Peak sampled process RSS was 333,717,504 bytes. See the
[execution record and report checksum](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/625#issuecomment-8235946245).

### Remembering a door when the last view is misleading

[Study #628](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/628)
asks whether a single previous glimpse can resolve a missing door or a
false second door. The real room still has one exit. The sensor edits
only the public 7×7 image, before either network sees it. When a wall
faces the agent one cell ahead, the obscured view copies the center
wall over closed side doors on that row. The ambiguous view copies a
single closed door onto the opposite wall at the same distance from
center. The stress test hides doors on both the one-cell and two-cell
rows wherever their center is a wall. It tests loss of the preview,
without claiming that every earlier view is uninformative.

The adapter in `src/adapters/minigrid_exit_memory.py` predicts the two
diagonal door bits on every frame. Its inputs are the five current exit
features and the preceding frame's two closed-door bearings two cells
ahead. The frame control gets zeros in those last two channels. Both
groups keep the same recurrent cue memory, timing model and action head
from #625, reproduced on TRAIN and then frozen. Only the repair network
has access to the preview. It gets no condition label, time, key color,
reward, action or layout identifier. Each episode starts with an empty
preview and a fresh recurrent state.

Both repair networks have 322 parameters and the same initialization
within each of 12 seeds. The history model has two more active inputs.
A 32-unit ReLU layer feeds two independent logits. A nonnegative logit
sets its bit. All other features pass through unchanged. Why this
design? A clean TRAIN frame supplies both targets without requiring a
teacher to choose an action from a deliberately misleading image.
Replay the 290 successful TRAIN positions in order under clear,
obscured and ambiguous sensing. Fit on all 870 examples for 192 Adam
updates at 0.03 with binary cross entropy. Finish all fits before any
probe. No-preview sensing appears only in evaluation.

Each model gets the 64 clear cases from #625, then the 32 shifted
cases under each of the three interventions. Compare the same model
seeds, cue colors, key orders, offsets and delays. These are reused
probe rooms. The new challenge is the sensor. D remains sealed.
The runner records the seven repair inputs and 17 action inputs as
bit masks with the first feature in the least significant bit. After
closure it records clean targets and a hash of the sensed image on
the first frame with a wall ahead and a side door. These allow checks
for indistinguishable observations and exact clear-route retention.

With the optional dependencies and single-thread settings above, use
`--describe` to inspect the schedule without executing it. A new run
requires an unused output path and the applicable resource admission.

```powershell
python -B -m scripts.run_minigrid_exit_memory --describe
python -B -m scripts.run_minigrid_exit_memory --output exit-memory.json
python -B -m pytest -q tests/test_minigrid_exit_sensor.py tests/test_minigrid_exit_memory.py
```

#### What one glimpse recovered

**The history model reproduced the clear route in all 768 trials
with a missing door or a false second door.** Without the earlier
glimpse it solved exactly one member of each left/right pair.
All 12 seeds showed the same pattern.

| Public view | Frame successes | History successes | Frame return | History return |
|---|---:|---:|---:|---:|
| Clear, all rooms | 768/768 | 768/768 | 171.30 | 171.30 |
| Obscured, shifted | 192/384 | 384/384 | 27.30 | 54.60 |
| Ambiguous, shifted | 192/384 | 384/384 | 27.30 | 54.60 |
| Obscured without preview, shifted | 192/384 | 192/384 | 27.30 | 27.30 |

Returns are sums of native rewards. Under each of the two main
interventions, the history model solved 192/192 one-cell shifts
and 192/192 two-cell shifts. The frame control solved 96/192 at
each width. Each intervention yielded 192 paired gains and no losses.
A model with the preview solved 32/32 cases per seed in each condition.
The frame control solved 16/32.

For each intervention, all 192 pairs of opposite exits had identical
sensed images at the decision, verified by hashing the entire frame.
With the preview, the history model restored the correct two bits in
384/384 obscured and 384/384 ambiguous decisions. It reproduced the
earlier clear-view policy's full feature stream, actions and rewards
in every case. The frame control restored the exact bearing in 0/384
obscured and 32/384 ambiguous decisions. It turned the same way in
both members of every pair, so it could succeed without reconstructing
the door. Removing the preview made both groups take identical actions
on all 384 stress episodes. All failed episodes timed out.

Both groups reproduced #625's action inputs, actions and rewards on
every clear episode. Across all 3,840 probes, the first turn was on
time toward the correct key, followed by pickup and realignment.
In each group 240 clear successes used the final permitted action.
The history model also used all 16 actions for 192 successes in each
main intervention. The frame control had 96 such successes in each.
Both had 96 in the stress test.

All training episodes, the 48 recurrent fit records and the 12 rich
action head fits matched #625. All 3,872 episodes closed. The study
used 348 teacher actions, 28,608 frame actions, 28,320 history actions
and 11,520 optimizer updates. Elapsed time was 63.12 seconds with
340,201,472 bytes peak sampled process RSS. See the
[execution record and checksum](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/628#issuecomment-8250203754).

These results establish recovery from a visual interruption after a
useful glimpse in deterministic rooms. They leave open longer gaps,
uncertain previews and choosing between two physically usable doors.
The preview buffer and its viewing distance were fixed by design.
The network learned how to use those bits. It had no way to retain
them for another step.

### Retaining an exit bearing through a key pickup

[Study #632](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/632)
varies the number of native actions between a glimpse and the end-wall
decision. The agent walks, turns to the cued key, picks it up and turns
back. No actions or repeated frames are inserted to extend the delay.

The camera in `src/adapters/minigrid_exit_shutter.py` uses public
pixels and the first public heading. For a delayed trial it exposes a
distant door only when aligned at one chosen distance. During turns
the camera projects the door position onto the original approach
axis so that a side view cannot refresh the glimpse. A door two or
more cells away along that axis is covered with wall pixels outside
the allowed view. At the end wall the #628 obscured or ambiguous
sensor still applies. Nothing changes in the physical room.

The distance setting 2 preserves the original #628 camera. Settings
3 through 6 specify the viewing distance in cells. Setting 7 removes
all distant views. A distance can recur after turning back at the key.
The observed delay starts at the **last** preview. After closure the
runner hashes all sensed frames after that preview through the decision
to compare opposite exits. With no preview the hash starts at reset.

The new visual GRU has eight units, no bias and two inputs. Each input
flags a closed door on one side of a wall-centered row two to six
cells ahead. Only past previews enter the GRU before each prediction.
Its state and the five current exit features feed a 32-unit ReLU layer
and two logits. A skip adds +3 for a visible bit and −3 for an absent
bit. This favors preserving clear images while allowing either bit to
change on every frame. A nonnegative logit sets the corresponding bit.
The memory model never sees a clock, delay, cue label, layout or sensor
setting. The separate #625 action and cue networks remain frozen.

Train the 754 visual parameters on 24 successful TRAIN episodes
replayed under seven conditions. These cover clear views and both
interventions with settings 2, 3 and 4. Targets are the diagonal bits
after the distance restriction and before end-wall corruption. This
avoids teaching reconstruction of hidden side views during pickup.
Use all 2,030 real positions in each of 192 Adam updates at 0.03 with
binary cross entropy. Padding contributes no loss. Complete every
fit before live evaluation.

Compare against the 322-parameter #628 one-frame model and a reset
control using the exact new weights. Resetting only the visual GRU
before processing the preceding preview preserves one-step information
and leaves the cue network untouched. The older model has different
inputs, capacity and training exposure. The reset comparison isolates
the contribution of the longer state in the trained model.

For each of 12 seeds per arm use 64 clear cases, 32 shifted cases per
intervention at each setting 2–5, 24 per intervention at 6 and 32
obscured cases without a preview. The shortest approach starts too
close for distance 6. Settings 5 and 6 are held out from training.
Rooms are reused from #625. D remains sealed. Use the single-thread
settings, optional dependencies and resource admission described above.

```powershell
python -B -m scripts.run_minigrid_exit_recall --describe
python -B -m scripts.run_minigrid_exit_recall --output exit-recall.json
python -B -m pytest -q tests/test_minigrid_exit_shutter.py tests/test_minigrid_exit_recall.py
```

#### Delayed recall results

The visual GRU turned toward the exit on **2,880/2,880 delayed
decisions** and finished 2,796 routes (97.1%). Both controls finished
1,440. At each delay the obscured and ambiguous versions gave the same
success counts. Every delayed trial contained one preview. For every
one of the 1,440 opposite-exit pairs per arm, the images after the
glimpse through the decision matched exactly by hash.

| View or measured gap | One frame | Reset | GRU | Return per control | GRU return |
|---|---:|---:|---:|---:|---:|
| Clear | 768/768 | 768/768 | 756/768 | 171.30 | 169.425 |
| 1 action | 768/768 | 768/768 | 744/768 | 109.20 | 105.45 |
| 5 actions | 384/768 | 384/768 | 744/768 | 54.60 | 105.45 |
| 6 actions | 384/768 | 384/768 | 744/768 | 54.60 | 105.45 |
| 7 actions | 384/768 | 384/768 | 744/768 | 54.60 | 105.45 |
| 8 actions | 288/576 | 288/576 | 564/576 | 34.20 | 67.20 |
| No preview | 192/384 | 192/384 | 192/384 | 27.30 | 27.30 |

Returns sum native rewards. TRAIN contained 32, 16, 16 and 32
corrupted decisions at gaps of 1, 2, 5 and 6 actions respectively.
At the two longer gaps absent from TRAIN the GRU completed 1,308/1,344
routes. Over all delayed trials it gained 1,426 successes and lost 70
relative to one frame, and gained 1,398 and lost 42 relative to reset.
It finished 1,536/1,536 one-cell shifts and 1,260/1,344 two-cell shifts.
Of those 2,796 successes, 1,488 needed the final action.

Ten seeds solved all 240 delayed trials each. Seeds 74 and 75 solved
184 and 212. The same seeds also lost 12 clear and 24 one-step routes.
In all 120 failures with a usable signal, the first wrong action came
three steps after the correct exit turn. Facing sideways with a door
beside the agent and a wall ahead, the model predicted an extra
diagonal door in the old direction. All failed trials timed out.
Every arm retained correct on-time key choice, pickup and realignment
in all 4,800 of its probes.

All #628 training episodes, base and visual fits and one-frame weights
matched. The one-frame policy reproduced the previous actions, features
and rewards in every clear and one-step trial. All 14,432 episodes
closed. The [run record](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/632#issuecomment-8250737354)
covers 219,816 actions, 11,520 updates, 258.17 seconds and 372,629,504
bytes peak sampled process RSS.

### Separating bearings by viewing direction

[Study #634](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/634)
is a follow-up prompted by the sideways errors in #632. It tests a
change to how the network stores observations. The four public camera
headings each get an eight-unit state with the same GRU weights.
All four advance every step. Only the heading of the preceding image
receives its preview. Other headings receive zeros, so turning away
does not pause the delay. The repair network reads the current heading.
Key choice, timing and action selection use the same frozen policy.

This intervention uses public direction and 32 visual state values
instead of eight. It increases inference work without adding learned
parameters. There is no route or action override. All training uses
the original single-state network. At evaluation the indexed version
uses those same weights. Reproduce the original 12 fits on TRAIN and
compare indexed routes to the retained #632 report. For new seeds
76–87 run both versions with the same weights on the same 400 cases
per seed. These are fresh initializations in previously studied rooms.

```powershell
python -B -m scripts.run_minigrid_exit_recall --indexed --describe
python -B -m scripts.run_minigrid_exit_recall --indexed --output indexed.json
```

#### Results by viewing direction

**The indexed model recovered all 120 failures with a usable signal
on the original seeds.** Its clear and one-step actions matched all
1,536 corresponding #628 routes. The reproduced TRAIN trajectories,
48 original base fits, 12 action heads and 12 recurrent repair fits
matched #632. The single-state numbers for seeds 64–75 below are
from that frozen run. Both versions ran live on seeds 76–87.

| Public view | Original single | Original indexed | Fresh single | Fresh indexed |
|---|---:|---:|---:|---:|
| Clear | 756/768 | 768/768 | 758/768 | 764/768 |
| 1 action | 744/768 | 768/768 | 748/768 | 760/768 |
| 5–6 actions | 1,488/1,536 | 1,536/1,536 | 1,488/1,536 | 1,520/1,536 |
| 7–8 actions | 1,308/1,344 | 1,344/1,344 | 1,308/1,344 | 1,332/1,344 |
| No preview | 192/384 | 192/384 | 188/384 | 188/384 |
| Sum of native returns | 685.725 | 703.800 | 685.700 | 697.150 |

On the fresh seeds indexing gained 56 delayed successes and lost
none. It gained 24 clear or one-step successes and lost six. Those
six losses followed selection of the left key on a five-move approach
with the exit two cells right. All 40 indexed timeouts with usable
evidence occurred on seed 79. In each, the first wrong turn came three
steps after the correct exit decision. The camera showed a wall ahead
and a door to the left. The network added a false diagonal door to
the right. This also occurred with no earlier preview in the sideways
view. A stale bearing alone cannot explain every error.

Across all 24 indexed seeds the network reconstructed the bearing
and turned correctly on **5,760/5,760 delayed trials**. It completed
5,732 (99.5%), including 2,676/2,688 at the two delays absent from
TRAIN. It solved all 3,072 one-cell shifts and 2,660/2,688 two-cell
shifts in this delayed set. Of the successes, 3,056 used the last
action. Twenty-three seeds solved 240/240 delayed trials and seed 79
solved 212. Without any glimpse the indexed model solved 380/768.
Opposite exits yielded identical intervening image hashes in every
delayed pair. The result concerns these deterministic rooms, a
single real door and public heading information.

All 14,400 live probes in this follow-up retained correct on-time cue
choice, pickup and realignment. All 14,432 episodes closed, including
the 32 TRAIN episodes. There were 348 teacher, 145,000 indexed and
72,592 single-state actions. The [run record](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/634#issuecomment-8251209720)
covers 18,432 training updates, 275.90 seconds and 375,881,728 bytes
peak sampled process RSS.

### Can a wall beside a door create a second door?

[Study #638](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/638)
tests the spurious diagonal predictions seen after turning sideways.
The #634 indexed GRU has zero state in a direction with no prior
preview. Its biased readout can still predict a door from a wall and
an adjacent door alone. The new model evaluates the same readout
twice, once with the actual memory and once with zero memory. It
adds their difference to the signed logits for the visible pixels.
For current features x, visual state h and readout f, the correction
is `f(x, h) − f(x, 0)`.

With no remembered evidence this difference is exactly zero. With
evidence the network can still reconstruct a missing door or remove
a mirror image. This constraint is on visual predictions. The policy
receives no instructions about when or where to turn. The extra
readout increases computation without adding parameters.

The three arms start with the same visual parameters in each seed.
All use four heading states and the same frozen cue and action policy.

| Arm | Successful TRAIN episodes for visual repair | Readout |
|---|---:|---|
| Indexed | 24 | #634 |
| Expanded | 32 | #634 |
| Anchored | 32 | Correction relative to empty memory |

The eight extra demonstrations put the exit one column off center in
a room with a three-cell end wall. The agent faces a wall just as the
door comes alongside. Only the repair network trains on these extra
examples. Each arm uses 192 full-batch Adam updates at 0.03 and the
same seven TRAIN views as #632. No tuning follows the probes.

Three new floor plans are reserved for transfer. Each has both door
directions, key orders and cue colors. Walls are identical across
opposite exits within each shape.

| Probe | Floor plan | Approach | Key row | Shift | Shortest route |
|---|---|---:|---:|---:|---:|
| T | Single-file stem opening at the keys | 4 | 3 | 1 | 14 |
| Flare | Narrow approach widening to five cells | 3 | 5 | 2 | 16 |
| Wing | Asymmetric stepped walls | 5 | 4 | 1 | 16 |

For seeds 64–99 test all three arms on the 24 cases under six views.
Use clear images, obscured and mirrored doors at camera settings 2 and
5, and obscured doors with no preview at setting 7. Seeds 88–99 are
new. Also test the anchored version on every #634 case for seeds
64–87 and compare against that retained report. Keep D sealed.

After each episode compare both predicted diagonal bits on every
action frame with the public image after the distance shutter and
before the end-wall edit. A wrong side incurs both a false positive
and a miss. Count frames with a visible adjacent door separately.
A hidden real door with no glimpse still counts as a miss if the
network predicts neither side. Report navigation separately because
a correct guess can finish the route without a correct prediction.

With the optional dependencies, single-thread settings and required
resource admission, inspect or run the protocol with an unused path.

```powershell
python -B -m scripts.run_minigrid_exit_geometry --describe
python -B -m scripts.run_minigrid_exit_geometry --output geometry.json
python -B -m pytest -q tests/test_minigrid_exit_geometry.py tests/test_minigrid_exit_predictions.py
```

#### Geometry transfer and false door results

**The anchored model made no false diagonal predictions in 224,736
action frames.** With usable evidence it also missed no door bits.
It completed all 4,320 transfer trials and 8,832 familiar trials
with a clear view or a preview. Without a glimpse it completed
816/1,632, exactly half.

Each new floor plan contributed 1,440 transfer trials with evidence.
These cover 36 seeds, both shifts, both key orders, both cue colors
and five camera settings. The table separates route completion from
visual accuracy. False and missed counts refer to individual bits.

| Model | T | Flare | Wing | False bits | Missed bits | Total return |
|---|---:|---:|---:|---:|---:|---:|
| Indexed | 1,440 | 1,430 | 1,430 | 70 | 0 | 592.0 |
| Expanded | 1,440 | 1,440 | 1,440 | 0 | 84 | 594.0 |
| Anchored | 1,440 | 1,440 | 1,440 | 0 | 0 | 594.0 |

All 20 indexed failures were on seed 79. The indexed model made 60
of its 70 false predictions while a door was visibly alongside the
agent. Even in the T, where it finished every route, it invented 20
door bits. The additional demonstrations alone recovered all 20
failed routes. Anchoring eliminated the expanded model's 84 misses
with exactly the same actions on all 4,320 trials. All three models
solved the 1,440 trials on the 12 new seeds with usable views.

The anchored model took the correct exit turn on all 1,728 new
seven-action delay trials. The intervening images through the turn
matched by hash in all 864 opposite-exit pairs. Every successful
flare and wing route used all 16 actions. The T took 14.

On familiar rooms the anchored model recovered all 40 prior failures
with evidence. It repeated the actions of all 8,792 previous successes.
On the full familiar schedule, including no-preview trials, the saved
#634 model made 88 false diagonal predictions in 9,024 frames with a
visible adjacent door. The anchored model made zero in 9,024 such
frames. Across familiar and transfer trials it saw 13,776 adjacent
frames. The original 24 seeds' base, action and indexed visual fits
matched the retained #634 record.

#### When the camera supplies no clue

| Model | New-room successes | False bits | Missed bits | Total return |
|---|---:|---:|---:|---:|
| Indexed | 428/864 | 761 | 652 | 59.0 |
| Expanded | 430/864 | 1,034 | 578 | 59.2 |
| Anchored | 432/864 | 0 | 886 | 59.4 |

With no preview the anchored model left both bits off at all 864
new and 768 familiar exit decisions. The action policy still turned,
solving one side of each balanced pair. Repeated views along failed
routes brought the total to 1,654 missed bits. Relative to the indexed
model, 118 failures became successes and 114 successes became failures
in new rooms. The corresponding counts in familiar rooms were 84 and
80. These changes provide no evidence of reliable navigation without
a signal. The rooms contain one real door and still share a straight
approach and a lateral path along the end wall.

All 25,152 live probes across the three models preserved on-time
choice of the cued key, pickup and immediate realignment. All 25,192
episodes closed, including 40 TRAIN episodes. The
[execution record and report checksum](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/638#issuecomment-8258453329)
cover 460 teacher actions, 384,288 policy actions, 41,472 updates,
508.56 seconds and 420,540,416 bytes peak sampled process RSS.

### Remembering which way to turn after a bend

In [#641](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/641)
the agent starts facing north. An opening on one side forces it to
turn east or west and walk two steps to a second junction. Both
paths there are open. The locked door is one step north or south
of the junction and one more step along the hallway. The correct
turn therefore depends on the new heading as well as the remembered
door position. For example, the northern door requires a right turn
after a left bend and a left turn after a right bend.

The camera exposes the distant door when both keys are alongside
the agent. Otherwise a wall covers it until contact. At the keys,
the network gets the peripheral door as four bits encoding left
or right and depth relative to the visible end wall. The original
#638 policy gets the central image with that peripheral door covered.
This separation keeps the early signal out of the old visual memory.
The camera uses public pixels. It receives no map, clock or target.

A learned bias-free write projects the four bits to 16 tanh units.
An identity recurrent connection preserves the sum across turns.
The readout uses the current heading relative to the start, the
front object category and the two lateral floor indicators to map
that memory to seven action scores. These add to the frozen policy
scores before a single greedy choice. With no peripheral signal,
the correction is exactly zero. The write and readout are learned.
The memory retention mechanism and visual categories are fixed.

Train on 16 successful 15-action demonstrations crossing both bend
directions, exit rows, key orders and cues. A teacher sees the clean
TRAIN image. Fit the additional weights to the camera-limited replay
with 192 full-batch Adam updates at 0.08 and a squared unit margin.
Test on yellow rooms with an extra step before the keys (long) or
between the keys and the bend (deep). Both require all 16 actions.
Use the same 24 initializations (64–87) in all conditions. At test
time, pool the depths within each side, exchange the depth inputs,
or reset only the added memory before each action as controls.
No teacher acts during testing.

With the optional packages, single-thread settings and resource
admission, use an unused path for the private report.

```powershell
python -B -m scripts.run_minigrid_exit_bend --describe
python -B -m scripts.run_minigrid_exit_bend --output bend.json
python -B -m pytest -q tests/test_minigrid_bend_layouts.py tests/test_minigrid_exit_bend.py
```

#### Bent corridor results

**Every seed finished all 32 bent probes.** The agent saw the exit
once, selected the key, returned to its original heading and turned
into the hallway. It made the final choice eight actions after the
glimpse in the long rooms and nine in the deep rooms. Every success
used the full 16 actions.

| Memory input | Reached junction on time | Long solved / 384 | Deep solved / 384 | Timeouts | Total return |
|---|---:|---:|---:|---:|---:|
| Intact | 768 | 384 | 384 | 0 | 76.8 |
| Depth pooled | 768 | 192 | 192 | 384 | 38.4 |
| Depth exchanged | 768 | 0 | 0 | 768 | 0.0 |
| Memory reset each step | 384 | 93 | 92 | 583 | 18.5 |

For each condition, count a junction arrival only if the agent
follows the correct shortest prefix through the corner and both
hallway steps. Every correct junction choice led to completion.
All failures timed out. Resetting memory also impaired the first
turn. Among the 384 on-time reset arrivals, the agent chose the
wrong way 185 times and tried to walk into the wall 14 times.
Seed 75 finished just one reset trial. Each other seed finished eight.

**The earlier depth signal controlled the later choice.** Across
384 pairs differing only in exit row, hashes of the entire central
view history, including heading, matched through the junction.
Pooling depth made the full input histories identical within each
pair. The agent then made the same choice for both doors and solved
one per pair. Exchanging depth recreated the opposite trial's input
history through the junction and reversed the turn in all 768 cases.
Neither intervention disturbed the first corner.

All 6,528 probes, including the controls and straight routes,
preserved on-time choice of the cued key, pickup and immediate
realignment. All 24 frozen policy digests and 3,456 straight episode
records matched the saved #638 results exactly. Those include
2,880/2,880 successes with evidence and 288/576 without a preview.
Across 53,184 straight action frames there were no false diagonal
bits and 589 misses, all in the no-preview condition.

These results cover one forced bend from a north-facing start,
two mirrored directions and two held-out spacings. They leave open
whether the policy can handle multiple bends or new starting
headings. The experiment tests a learned use of retained information
with a fixed carry mechanism and a structured camera.

The [execution record and checksum](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/641#issuecomment-8259470193)
cover all 6,584 closed episodes, 700 teacher actions, 102,336 policy
actions and 23,040 updates. The run took 189.06 seconds and peaked
at 358,559,744 bytes of sampled process RSS.

### Does the same policy work from a different heading and after two bends?

[Study #644](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/644)
rotates the complete 9×9 probe room, including the agent, cue, keys,
walls, door and goal. Each north-facing route has east-, south- and
west-facing counterparts. The agent still sees the native egocentric
image and compass heading. These rotations test whether absolute
heading interferes with a familiar view. They do not create four
independent floor plans.

The new route turns left or right, crosses one cell, then turns back
to its initial heading. After two more forward steps, the agent must
turn toward a locked door on its left or right. The key-row glimpse
shows the door beyond the first wall. A centered door can appear
in either mirrored route, so the side of the visible passage matters.
To prevent a second look at the decision, the camera covers side
doors until the agent faces one. Both policies receive this same
camera on two-bend routes and the original camera on one-bend routes.

The **reference** reconstructs #641 without showing it any two-bend
demonstrations. The **joint policy** starts from the same frozen
#638 backbone. Its new readout learns from 16 short north-facing
demonstrations of each route family. Four additional input channels
locate the door relative to the visible passage when it lies beyond
the end wall. The shared 16-unit additive memory, contextual readout,
squared margin and 192 optimizer steps follow #641. The comparison
changes both the visual encoding and the training set. It cannot
isolate their individual effects.

Each condition crosses 12 seeds (64–75), four headings, two spacings,
two mirrored routes, two exits, two key orders and both cues. The
long rooms add a step before the keys and the deep rooms add a step
after pickup. Short demonstrations require 15 actions. Every test
route needs all 16. The probes use no teacher or action overrides.

With the optional dependencies and single-thread CPU settings,
inspect the schedule or use an unused report path under resource
admission.

```powershell
python -B -m scripts.run_minigrid_exit_switchback --describe
python -B -m scripts.run_minigrid_exit_switchback --output switchback.json
python -B -m pytest -q tests/test_minigrid_switchback_layouts.py tests/test_minigrid_exit_switchback.py
```

#### Heading and two-bend results

**Changing the starting heading preserved every action. Adding
a second bend exposed a failure.** The original policy solved only
12 of 1,536 two-bend trials. With the wider glimpse and short
two-bend training, the joint policy solved all 1,536 and reproduced
every one-bend action.

Each row below contains 1,536 probes. The corner and junction
columns count correct shortest paths up to that point. A missed
corner still counts against the completion rate. Each spacing
contributes 768 attempts.

| Route and policy | First corner | At exit choice | Long solved | Deep solved | Timeouts | Total return |
|---|---:|---:|---:|---:|---:|---:|
| One bend, reference | 1,536 | 1,536 | 768 | 768 | 0 | 153.6 |
| One bend, joint | 1,536 | 1,536 | 768 | 768 | 0 | 153.6 |
| Two bends, reference | 1,152 | 372 | 12 | 0 | 1,524 | 1.2 |
| Two bends, joint | 1,536 | 1,536 | 768 | 768 | 0 | 153.6 |
| Two bends, exit positions pooled | 1,536 | 1,536 | 384 | 384 | 768 | 76.8 |
| Two bends, exit positions exchanged | 1,536 | 1,536 | 0 | 0 | 1,536 | 0 |
| Two bends, memory reset each step | 768 | 0 | 0 | 0 | 1,536 | 0 |

All 12 reference fits matched the saved #641 record. Both policies
repeated its actions and returns in the 384 north-facing one-bend
trials. Across all seven conditions, the 8,064 comparisons of a
rotated trial with its north-facing counterpart matched in actions,
returns and input history through the scheduled choice after
expressing headings relative to the start. The original peripheral
channels never activated on two-bend routes. Only seeds 69 and 72
finished any of those routes without extra training, with eight
and four successes respectively.

The joint policy used one exit glimpse **10 or 11 actions before
the decision**. It turned away from the starting heading and back
again. All 768 opposite-door pairs had identical central image
histories through the choice. Pooling the two door positions within
each side made the full input histories identical. The policy then
chose the same way in both rooms and solved one per pair. Exchanging
the evidence recreated the opposite input history and reversed all
1,536 final choices. Both interventions preserved the preceding
12 actions. Resetting memory also impaired the earlier turns, so
that control alone cannot isolate the final decision.

Every one of the 10,752 probes preserved on-time selection of the
cued key, pickup and immediate realignment. All failures timed out.
The evidence covers rigid rotations and a fixed two-corner pattern
with an identity memory connection. Generalization to an unseen
sequence of bends remains open.

The [study receipt and checksum](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/644#issuecomment-8260409520)
cover 10,824 closed episodes, 940 teacher actions, 172,032 policy
actions and 13,824 updates. Execution took 233.30 seconds with
368,197,632 bytes of peak sampled process RSS.

**Separate test scope exception.** A legacy fixture filter
[ran ten simulator episodes](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/644#issuecomment-8259734526)
outside the study, including two scripted final-layout D cases.
No study model saw these observations. The counts above exclude
those fixtures. For synthetic checks of `tests/test_minigrid_key_door.py`,
select `-m "not minigrid_native"`. All 17 simulator cases in that
file now carry the marker. Default test coverage is unchanged.

### What transfers when a turn sequence is missing from training?

[Study #648](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/648)
counts the three left or right turns after the agent picks up the key
and faces down the corridor again. In a one-bend room these are the
corner, the exit choice and the turn toward the lock. In a two-bend
room they are the two corners and the exit choice. The same order
can occur in both families. The split therefore applies to the whole
order across both families, even when the turns serve different roles.

The #644 policy had seen all six orders. To test zero-shot transfer,
start each fit from the frozen #638 backbone, which had seen at most
two turns after realignment. Fit a fresh route head on 16 of the 32
short demonstrations. Freeze it before testing on the longer
north-facing rooms. The unit of novelty is a complete three-turn
order within that fit. The floor plans and camera come from #644.

| Comparison | Training group A | Training group B | What is withheld |
|---|---|---|---|
| Turn order | LRL, RLR | LLR, RRL, LRR, RLL | Each test order and its mirror |
| First direction | LLR, LRL, LRR | RLL, RLR, RRL | Every route starting on one side |

Train separately on A and B, testing each on all 64 probes. Each
probe counts once as familiar and once as held out per comparison
and seed. In the turn-order split, alternating turns coincide with
the far exit in one-bend rooms and the outer exit in two-bend rooms.
Holding out that group also withholds those exit positions. The
first-direction split keeps both positions. A separate coverage
control shows all six orders within the same budget by keeping
both cues and one counterbalanced key order per route.

Compare the original #644 action correction with one that shares
weights across reflections. The latter evaluates the same head on
the observed geometry and its horizontal reflection. It swaps the
reflected left and right scores back and averages both corrections.
The frozen cue and action policy runs once. Both corrections have
7,296 trainable parameters and use the same 240 TRAIN actions and
192 optimizer steps per fit. Reflection doubles the correction's
state and evaluation work. It supplies a symmetry assumption.
The model never receives a target order or a map.

Use the optional packages, single-thread CPU settings and resource
admission. Supply an unused output path for a fresh measurement.

```powershell
python -B -m scripts.run_minigrid_turn_transfer --describe
python -B -m scripts.run_minigrid_turn_transfer --output transfer.json
python -B -m pytest -q tests/test_minigrid_turn_folds.py tests/test_minigrid_turn_transfer.py
```

#### Zero-shot results

**Reflection helped when the first bend changed sides. Neither model
reliably transferred when both the order and its mirror were
missing.** All 12 seeds solved every familiar-order probe in the
two holdout comparisons. Each row below covers 768 held-out
attempts, including failures before the exit choice.

| Held out | Correction | One bend / 384 | Two bends / 384 | Solved / 768 | Total return |
|---|---|---:|---:|---:|---:|
| Order and mirror | Original | 89 | 0 | 89 | 8.9 |
| Order and mirror | Reflection | 89 | 0 | 89 | 8.9 |
| First direction | Original | 89 | 0 | 89 | 8.9 |
| First direction | Reflection | 384 | 380 | 764 | 76.4 |

All three 89-success results came on the same trials. The full
action traces differed. The successes were 45 LLR and 44 RRL
routes. Seed 75 solved one, each other seed eight.

**When the order and mirror were absent**, each model missed
384 first corners, 192 second corners and 103 exit choices. None
of the 384 two-bend probes reached the choice on time. Training on
alternating turns yielded all 89 successes on repeated turns.
Training on repeated turns yielded zero successes on alternating
turns. Each failed trial still contained a key-row signal.

The signal is a one-hot input to a learned linear write. With both
mirrors held out, a whole set of exit-position channels is inactive
throughout training. Reflection exchanges sides while preserving
position, so it cannot train those missing input columns. Pooling
the two positions made the reflection model reach every junction,
but it solved the familiar member of every opposite-exit pair and
none of the held-out members. The split exposes a gap in visual
coverage as well as in the order of actions. It cannot establish
that the memory faded during the delay.

**When the first direction was absent**, reflection recovered 675
failures and lost no previous successes. Eleven seeds completed
64/64 held-out trials. Seed 72 completed 60/64. Its four failures
came after left-first training, on right-first two-bend routes
with the outer exit and the key on the right. It turned left at
the first corner. The model trained only on right-first routes
solved all 384 left-first probes.

| Held-out side, reflection | Reached choice | Solved | Both exits solved / 384 pairs |
|---|---:|---:|---:|
| Intact evidence | 764 | 764 | 380 |
| Exit positions pooled | 768 | 384 | 0 |
| Exit positions exchanged | 764 | 0 | 0 |

On each successful trial one glimpse preceded the choice by 8 or
9 actions for one bend and 10 or 11 for two. The 380 pairs reaching
the choice in both rooms had matching central image histories.
Exchanging the signal reproduced the opposite room's input history
in all 768 trials and reversed the choice in all 760 cases that
reached the junction under both conditions.

**Coverage control.** With all six orders represented in the same
16-demonstration budget, the original correction solved 765/768
and the reflection correction solved 768/768. The three misses
were exit choices in deep one-bend rooms. The latter policy matched
all 768 north-facing action traces of the 32-demonstration #644
model. All 12 frozen backbone digests also matched.

Across all 13,824 probes, including interventions, the agent chose
the correct key on time, picked it up and immediately realigned.
All 6,562 failures were timeouts. The
[execution record and checksum](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/648#issuecomment-8261040534)
cover 13,896 closed episodes, 940 teacher actions, 221,184 policy
actions, 32,256 updates, 355.26 seconds and 397,561,856 bytes of
peak sampled process RSS. The study used no final-layout D episodes.

### Does separating passage side from door position help on new turn orders?

[Study #651](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/651)
reuses the 64 north-facing probes, both key orders, both cues and
12 seeds from #648. Each model learns from 16 short demonstrations
(240 actions and 192 updates). All models finish training before
the first probe. The [frozen protocol](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/651#issuecomment-8261286418)
defines the bounds and controls.

The original eight camera channels each describe a combination of
passage side and door position. The new encoding represents a glimpse
with five numbers. Two indicate whether the door is at or beyond the
end wall. One gives the passage side. The last two describe the
horizontal offset from the visible lane and the depth relative to
the wall. A blank frame contributes five zeros.

| Correction | What changes | Trainable parameters |
|---|---|---:|
| Reflection | Replays the eight-channel model from #648 | 7,296 |
| Separated | Replaces only the eight inputs with the five components | 7,248 |
| Local | Stores the components directly, selects features using the side pixels and shares the readout across headings | 1,872 |
| Aligned | Rotates the remembered offset into the current view before the same local readout | 1,872 |

**Why this comparison.** A door that was ahead of the agent before
a right turn is to its left after the turn.
The two smaller models use a fixed visual prior. When only one flank
shows empty floor, they compare that side with the remembered passage
side. When both flank indicators agree, they use the door offset
instead. Both retain the two wall indicators. Only the aligned model
uses the change in public heading to rotate the offset. This pair
isolates the rotation at equal capacity and initialization. The
comparison with the larger models changes several things at once.

All four average reflected action scores, learn seven score
corrections and leave the underlying cue and timing policy frozen.
The feature selection and rotation are hand-designed. Neither
supplies an action, route label, step count or map to the policy.

The strict split again withholds a turn order and its mirror,
which also removes an exit position in each room family. A second
split trains on LRL, LRR and RRL or on the complementary RLR, RLL
and LLR. In this **crossed split** every individual feature value
occurs during training. Every missing order has a mirror in training,
so reflection can help. The first-direction and full-coverage
controls from #648 are unchanged.

```powershell
python -B -m scripts.run_minigrid_turn_transfer --factors --describe
python -B -m scripts.run_minigrid_turn_transfer --factors --output factors.json
python -B -m pytest -q tests/test_minigrid_exit_coordinates.py tests/test_minigrid_exit_factors.py
```

#### Results with the visual components separated

**All 12 seeds solved all 64 strict holdouts with heading alignment.**
The previous model solved 89 of those 768 trials. Changing only
the input encoding brought that to 144. The largest gains came
with the shared local readout and the change of coordinates.

| Correction | One bend / 384 | Two bends / 384 | Strict total / 768 | Strict return | Familiar / 768 |
|---|---:|---:|---:|---:|---:|
| Reflection | 89 | 0 | 89 | 8.9 | 768 |
| Separated | 15 | 129 | 144 | 14.4 | 768 |
| Local | 184 | 384 | 568 | 56.8 | 576 |
| Aligned | 384 | 384 | 768 | 76.8 | 768 |

The separated encoding helped the agent reach the choice on 647
trials, up from 192. It recovered 129 two-bend trials but lost 74
previously successful one-bend trials. Of its 624 failures, 17 came
at the first corner, 104 at the second, 489 at the exit choice and
14 after a correct choice. Individual seeds solved 8 to 23 of 64.

Both smaller models reached all 768 choices. Without rotation, all
200 errors were one-bend exit choices. Eleven seeds solved 48 trials
and seed 75 solved 40. This model also missed familiar routes and
had positive final training loss in all 84 fits. Alignment allowed
the model to fit the demonstrations and transfer. The 200-trial
difference therefore includes an advantage during fitting.

| Correction | Crossed / 768 | First direction / 768 | Full coverage / 768 |
|---|---:|---:|---:|
| Reflection | 768 | 764 | 768 |
| Separated | 764 | 754 | 768 |
| Local | 576 | 576 | 576 |
| Aligned | 768 | 768 | 768 |

The original reflection model already solved the crossed split,
where a mirror was available for every missing order. Its difficulty
on the strict split depends on which combinations were missing.
The aligned model matched the action sequences of the #648
full-coverage model on all 5,376 intact probes across the seven fits
per seed. The 12 backbone records, 60 shared reflection fits and
3,840 corresponding intact probe records reproduced #648 exactly.

#### Did the agent use the remembered exit?

Each strict pair contains one held-out and one familiar exit in
the same fitted model. The rooms differ in exit position. Their
central camera histories matched through the choice. The single
glimpse came 8 or 9 actions earlier in one-bend rooms and 10 or
11 earlier in two-bend rooms.

| Aligned evidence | Strict held / 768 | Both strict exits solved / 768 pairs | Crossed held / 768 |
|---|---:|---:|---:|
| Intact | 768 | 768 | 768 |
| Positions pooled | 384 | 0 | 384 |
| Positions exchanged | 0 | 0 | 0 |

Every intervention reached the choice. Pooling preserved passage
side and erased displacement, making the two input histories
identical. Exchanging positions reproduced the other room's history
and reversed every choice, including on familiar routes.

All 27,648 probes preserved the correct cue-based key turn, timing,
pickup and immediate realignment. The 7,285 failures across all
models and interventions were timeouts. The
[execution record and checksum](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/651#issuecomment-8261647244)
cover 27,720 closed episodes, 940 teacher actions, 442,368 policy
actions, 73,728 updates, 787.52 seconds and 461,156,352 bytes of
peak sampled process RSS.

These are repeated trials on the same north-facing room families
and six three-turn orders. Longer sequences, new floor plans and
learning the coordinate transformation itself remain untested.
The study used no final-layout D episodes.

### How far does the frozen turn policy transfer along a corridor?

[Study #654](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/654)
changes the number of forward moves along three parts of the route.
The approach runs from the cue to the keys. The stem runs from the
keys to the first corner. In a two-bend room the return leg runs
from the second corner to the exit choice. The lateral crossing
stays fixed so the same camera can still see the door at the keys.

The bend demonstrations used one approach step, two stem steps
and, where applicable, two return steps. Earlier probes added one
step to either the approach or the stem. The new rooms test longer
segments individually and in combination. Some approach delays
have precedents in straight rooms. Novelty refers to these lengths
in bent rooms and to the missing turn orders within each fit.

**Why vary the action cap.** The original probes already needed all
16 actions. Each new room allows exactly the shortest solution,
including turning, pickup, unlocking and entry into the goal.
A search on synthetic copies of the grids checked both key choices
in all 80 rooms. Existing layouts retain their original limits.
The policy receives no length, step count, deadline or map.

The [frozen protocol](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/654#issuecomment-8262004280)
reconstructs the two strict aligned fits from #651 for each of
12 seeds. The runner checks a combined digest of all 12 backbones
and 24 readouts before it opens any probe. Each fit replays the
64 original room and cue combinations, then attempts 160 new
combinations with intact, pooled and exchanged exit positions.
No probe supplies a demonstration or changes a weight.

Each length condition has two sides, two exit positions, two key
orders and two cues. Each combination is familiar to one fit in
turn order and missing, along with its mirror, from the other.
Both fits see the new physical length for the first time during
evaluation. Each condition therefore has 192 trials per novelty
group across seeds. All failures count, even before the choice.

```powershell
python -B -m scripts.run_minigrid_turn_transfer --lengths --describe
python -B -m scripts.run_minigrid_turn_transfer --lengths --output lengths.json
python -B -m pytest -q tests/test_minigrid_length_layouts.py tests/test_minigrid_length_transfer.py
```

#### Results on longer routes

**The frozen policies solved all 1,920 held-out trials and all 1,920
familiar-order trials at the new lengths.** Each seed solved 160/160
held-out trials. Each direction of transfer contributed 960 successes.
The 12 backbone records, 24 aligned fits and 1,536 original probe
records matched #651 exactly.

| Bends | Approach | Stem | Return leg | Total actions | Glimpse to choice | Held solved |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 2 | — | 18 | 8 | 192/192 |
| 1 | 10 | 2 | — | 24 | 8 | 192/192 |
| 1 | 1 | 4 | — | 17 | 10 | 192/192 |
| 1 | 10 | 4 | — | 26 | 10 | 192/192 |
| 2 | 4 | 2 | 2 | 18 | 10 | 192/192 |
| 2 | 10 | 2 | 2 | 24 | 10 | 192/192 |
| 2 | 1 | 4 | 2 | 17 | 12 | 192/192 |
| 2 | 10 | 4 | 2 | 26 | 12 | 192/192 |
| 2 | 1 | 2 | 3 | 16 | 11 | 192/192 |
| 2 | 1 | 2 | 4 | 17 | 12 | 192/192 |

The longest two-bend route tested two delays in one episode. The
agent moved forward ten times before turning to the correct key.
It then used the glimpse from the key row twelve actions later to
choose the exit. Changing the cue or swapping the keys reversed
the key turn and preserved the exit choice on every intact trial.

| Exit evidence | Held solved | Familiar solved | Both exits solved | Held total return |
|---|---:|---:|---:|---:|
| Intact | 1,920/1,920 | 1,920/1,920 | 1,920/1,920 | 192 |
| Positions pooled | 960/1,920 | 960/1,920 | 0/1,920 | 96 |
| Positions exchanged | 0/1,920 | 0/1,920 | 0/1,920 | 0 |

Opposite exits produced identical central camera histories through
the choice. Pooling the position signals made the entire input
histories identical and the agent took the same turn in both rooms.
Exchanging positions reproduced the opposite room's history and
reversed all 3,840 choices. Neither intervention changed any action
before that choice.

Across all 11,520 new trials the agent picked the correct key on
time, immediately realigned and reached the exit choice. All 5,760
failures were timeouts following an incorrect exit choice during
the interventions. The [execution record and checksum](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/654#issuecomment-8262217339)
cover 13,128 closed episodes including reconstruction and replay,
940 teacher actions, 258,432 policy actions, 13,824 updates,
413.58 seconds and 390,619,136 bytes of peak sampled process RSS.

The agent still starts facing north and uses #651's fixed feature
selection and coordinate rotation. The test varies travel distance
within two corridor families and six turn orders. It leaves open
whether the agent can cross a wider lateral passage, handle another
bend or remember an exit that falls outside the key-row view.
No final-layout D episodes were used.

### Can the frozen policy cross a wider lateral passage?

[Study #657](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/657)
lengthens the sideways crossing after the first corner. A one-bend
route now crosses three or five cells instead of two. A switchback
crosses two or five instead of one. The passage stays one cell wide
along the crossing. The distance to the next turn is what changes.

The 64 new rooms start facing north. The cue precedes the keys by
one or six forward moves. The stem and the switchback return each
take two. The one-bend rooms also have a wider, symmetric key alcove
to keep both possible door positions in sight from the keys when
the camera is wide enough. A synthetic shortest-path search checked
that neither key choice gives a shortcut. Each probe allows exactly
the required 16–24 actions.

The [frozen protocol](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/657#issuecomment-8262736269)
reuses both strict turn-order splits from #651, including the mirror
exclusion. Every fit sees both cues, key orders, directions and exit
positions during testing. Each of 12 seeds contributes 128 held
and 128 familiar trials per condition across the two fits. All
crossing distances are new within their room family.

**Why separate visibility from recognition.** A door can fall outside
the camera or land on a pixel the old detector ignores. Three
conditions distinguish these failures.

- **Original** uses the unchanged seven-column camera and readout.
- **Aligned 7** finds the end of the visible floor along the crossing
  and translates the distant pixels to the columns used in training.
  It has only the original image and leaves a clipped crossing alone.
- **Aligned 13** uses the same translation with thirteen columns
  at the key row. MiniGrid supplies a wider occlusion-masked view
  from the same pose. Only the nearest seven rows are used. The
  agent takes no extra action and receives its usual seven-by-seven
  image. All other frames use the original field of view.

The translation uses visible floor and walls. It moves both candidate
exit positions together, without access to the route, cue label,
map or target. It is a hand-designed camera change. The learned
weights, heading alignment and eight exit channels remain fixed.
Two further conditions pool or exchange the position signals after
the wider image is aligned.

```powershell
python -B -m scripts.run_minigrid_turn_transfer --lateral --describe
python -B -m scripts.run_minigrid_turn_transfer --lateral --output lateral.json
python -B -m pytest -q tests/test_minigrid_lateral_layouts.py tests/test_minigrid_lateral_transfer.py
```

#### Visibility and transfer results

**The unchanged policy and camera solved 228 of 1,536 held-out
trials.** Aligning the original pixels raised this to 516. With
the wider aligned glimpse the same frozen policy solved all 1,536,
including every trial with a five-step crossing. The previous 12
backbone records, 24 strict fits and 1,536 intact replay records
matched #651 exactly.

| Route | Sideways steps | Original | Aligned 7 | Aligned 13 | Glimpse to choice with aligned 13 |
|---|---:|---:|---:|---:|---:|
| One bend | 3 | 88/384 | 88/384 | 384/384 | 9 |
| One bend | 5 | 44/384 | 44/384 | 384/384 | 11 |
| Switchback | 2 | 96/384 | 384/384 | 384/384 | 11 |
| Switchback | 5 | 0/384 | 0/384 | 384/384 | 14 |

The table combines the two cue delays, which had equal success
counts within each row. On the two-step switchbacks the original
camera saw both possible exit positions. The old detector treated
the outer door as a one-bend signal and missed the inner door.
Aligning those same pixels recovered 288 held trials. On every
other crossing the original view contained no door at the keys.
The two seven-column conditions then produced identical action
sequences. The wider glimpse recovered the remaining 1,020 trials.

| Condition | Held reached choice | Held solved | Familiar solved | Both exits solved | Held return |
|---|---:|---:|---:|---:|---:|
| Original | 576 | 228 | 228 | 0 | 22.8 |
| Aligned 7 | 768 | 516 | 516 | 384 | 51.6 |
| Aligned 13 | 1,536 | 1,536 | 1,536 | 1,536 | 153.6 |
| Aligned 13 pooled | 1,536 | 748 | 748 | 0 | 74.8 |
| Aligned 13 exchanged | 1,536 | 0 | 0 | 0 | 0 |

Each count is out of 1,536. Each pair compares opposite exits under
one fit, holding cue, key order, passage side and distances fixed.
Individual seeds solved 8–22 of 128 held trials with the original
camera, 32–46 with aligned 7 and 128 with aligned 13.

The wider view supplied a single signal at the keys. The central
histories matched through the choice in every opposite-exit pair.
Exchanging exit positions reproduced the other room's input history
and reversed all 3,072 choices. Pooling the positions made each
pair's inputs identical. In 40 pairs the agent tried to move forward
at the choice and failed in both rooms. All 40 occurred on five-step
one-bend crossings, accounting for the pooled score below half.
Neither intervention changed an earlier action.

In all 15,360 new trials the agent turned toward the correct key on
time, picked it up and immediately realigned. Changing the cue or
key order under aligned 13 reversed the key turn and preserved the
exit choice. All 9,304 failures were timeouts. The first missed
step was at the first corner in 2,496 trials, the second corner in
960 and the exit choice in 5,848.

The [execution record and checksum](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/657#issuecomment-8263046568)
cover 16,968 closed episodes including reconstruction and replay,
940 teacher actions, 327,936 policy actions, 13,824 updates,
518.03 seconds and 407,089,152 bytes of peak sampled process RSS.

The result establishes transfer of the frozen controller when the
camera supplies a usable glimpse. The wider sensor and alignment
were supplied by the experiment. The test leaves open whether the
agent could find the exit later using only its original field of
view. It used no final-layout D episodes.

### Can the agent find the exit after turning with the original camera?

[Study #660](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/660)
uses only the original seven-by-seven observations in the wider
passages from #657. A door outside that view at the keys can come
into sight after a turn. On the one-bend routes both possible exits
are visible after the first turn. On switchbacks only the outer door
can be seen from that angle. Both are visible after the second turn.

**When evidence is available.** A fixed shutter hides closed doors
from the new model at the keys and through pickup. Once the agent
is carrying a key and has regained its initial heading, the shutter
allows one glimpse on a subsequent heading change. It samples the
two columns immediately beside the forward axis, ahead of the agent.
An empty view leaves the shutter available for a later turn. A door
directly in front at contact stays visible for unlocking.

The shutter uses only public pixels and heading history. It receives
no action, clock, map, family label or target. There is no extra
camera exposure or pixel alignment. This experiment supplies the
glimpse opportunity. The network learns how to navigate before the
glimpse, encode the visible side and act on it later.

**What changes in the network.** The cue and timing policy stays
frozen. A new correction to its seven action scores stays at zero
until the agent has picked up the key and realigned. A learned
offset lets the readout influence the first corner even with no
door in memory.
Two learned writes map the left and right door channels into
16 units. An identity recurrent connection preserves that state
when the shutter closes. The readout uses the local front and side
pixels and whether the current view is perpendicular to the view
at acquisition. Mirrored views share weights. No rule selects a
turn or overrides an action.

The [frozen comparison](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/660#issuecomment-8263484516)
uses the same 16 short demonstrations, 240 action labels and 192
updates per fit as #657. The two models use the same raw episodes
with different shutters. Each of 12 seeds has separate fits for
alternating and repeated turns. A held order and its mirror are
absent from that fit. The earlier correction has 1,872 trainable
parameters and the new one has 3,632. The comparison changes both
the observation schedule and the readout. The interventions below
isolate the role of the new memory within a single frozen fit.

```powershell
python -B -m scripts.run_minigrid_turn_transfer --after-turn --describe
python -B -m scripts.run_minigrid_turn_transfer --after-turn --output late.json
python -B -m pytest -q tests/test_minigrid_late_view.py tests/test_minigrid_late_exit.py
```

#### Wider routes with later evidence

**All 12 seeds solved every held-out trial with the original camera.**
The new model recovered 1,308 of the previous model's failures
without losing a success. Each seed solved 128/128 held trials.
The previous model solved 8–22 per seed.

| Route | Crossing | Previous held | Late held | Glimpse arrives | Actions until choice |
|---|---:|---:|---:|---|---:|
| One bend | 3 | 88/384 | 384/384 | After first turn | 3 |
| One bend | 5 | 44/384 | 384/384 | After first turn | 5 |
| Switchback | 2 | 96/384 | 384/384 | After second turn | 2 |
| Switchback | 5 | 0/384 | 384/384 | After second turn | 2 |

Every wider trial with the new model supplied exactly one signal.
It arrived on the first frame after the indicated turn, even when
the door had been visible at the keys. On the five-step switchback
the agent had to navigate the entire crossing and turn again before
receiving any exit information.

#### Does the new policy need the stored signal?

Pooling replaces the two side channels with their mean. Exchange
swaps them. Erasure preserves the actual glimpse and clears only
the learned visual trace before the next step. The cue state,
navigation offset and axis of acquisition remain available.

| Original camera | Held reached choice | Held correct choice | Held solved | Familiar solved | Both exits solved | Held return |
|---|---:|---:|---:|---:|---:|---:|
| Previous | 576 | 228 | 228 | 228 | 0 | 22.8 |
| Late, intact | 1,536 | 1,536 | 1,536 | 1,536 | 1,536 | 153.6 |
| Late, pooled | 1,536 | 744 | 384 | 384 | 0 | 38.4 |
| Late, exchanged | 1,536 | 0 | 0 | 0 | 0 | 0 |
| Late, erased | 1,536 | 744 | 384 | 384 | 0 | 38.4 |

All counts are out of 1,536. The two rooms in each pair differ in
exit position. Their masked central histories matched through the
choice. Exchanging the signal reproduced the other room's input
history and reversed all 3,072 choices. None of the interventions
changed an action before the decision.

**Why erasure reduced success to 25%.** The agent still reached
every junction. It chose correctly on 744 held trials but completed
only 384, all on switchbacks. The other 360 correct choices were
in one-bend rooms. After turning and moving one step, the agent
turned away from the lock. The signal mattered for that second
decision too. Pooling and erasure produced identical action
sequences in all 3,072 trials despite different input histories.

All 15,360 wide trials preserved the correct cue-based turn on
time, pickup and immediate realignment. Changing the cue or key
order under the intact late model reversed the key turn while
preserving the exit choice. All 10,296 failures across the earlier
model and the interventions were timeouts.

The 12 backbones, 24 earlier fits and 4,608 original-camera replay
records matched #657 exactly. Both models solved all 1,536 narrower
probes with identical actions. The [execution record and checksum](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/660#issuecomment-8263831924)
cover 18,504 closed episodes, 940 teacher actions, 352,512 policy
actions, 18,432 updates, 547.24 seconds and 415,367,168 bytes of
peak sampled process RSS.

Later acquisition shortens the required memory interval to two
through five actions here. The experiment does not establish that
the network can learn when to look without the shutter, or retain
the later signal over longer delays. No final-layout D episodes
were used.

### Can the network learn when to store the exit?

In [study #663](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/663)
the network learned when to write from the original seven-by-seven
camera. **It matched the fixed shutter on every wide route but missed
96 of 1,536 narrower replays.** Those misses occurred before or at the
exit decision. The agent still remembered the cue, picked up the
correct key on time and realigned in every probe.

#### Learning to wait

A small network scores left and right against a wait score of zero.
It sees closed-door occupancy in all seven columns across all depths,
including a separate encoding of the agent's row. It also sees the
positions of keys and the local flanks, carried object and front cell.
A copy of the previous local scene supplies short-term context.
Pooling the non-door features across reflections prevents the model
from using the side of the opening it just passed as a shortcut for
the exit. The same eight hidden units score each reflection.

The network gets one write. It can spend that write even on the first
frame or with no door in view. It gets no clock, turn detector, heading,
action history, route label or shutter signal. The existing navigation
path still masks remote and side doors to prevent a second route for
exit information. It keeps front contact for unlocking. The frozen
cue policy and the #660 action correction retain their original
pickup and realignment behavior.

**Training supplies timing supervision.** On the short demonstrations,
the longer of the two forward runs between the last three turns
leads to the exit decision. We label the first frame of that run
with the following expert turn and label the other frames wait.
This annotation uses TRAIN actions only. The experiment tests whether
a visual policy can transfer that timing to new distances and orders.
Learning the acquisition objective from reward alone remains open.

The [frozen protocol](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/663#issuecomment-8264143479)
uses the #660 partitions, with each held order and its mirror absent
from training. Each arm fits the same 400-parameter visual scorer
and 3,632-parameter recurrent action correction on 16 demonstrations.
Both receive 240 frames, 96 scorer updates and 192 correction updates.
The control uses the #660 shutter to decide **when** to write and
the network to decide **which side**. All 24 paired fits had identical
weights, including the action correction. Only the timing decision
differs at test.

```powershell
python -B -m scripts.run_minigrid_turn_transfer --learn-gate --describe
python -B -m scripts.run_minigrid_turn_transfer --learn-gate --output gate.json
python -B -m pytest -q tests/test_minigrid_gate_pixels.py tests/test_minigrid_exit_gate.py
```

#### Wider passages

Each of the 12 seeds solved all 128 held trials with learned timing.
The two arms took identical actions on all 3,072 wide trials.
The learned gate wrote the visible side on the first frame after
the first corner on one-bend routes and after the second corner on
switchbacks. That left three or five actions before the one-bend
choice and two on switchbacks. There were no writes on blank views
through the decision.

| Acquisition | Held reached choice | Held correct choice | Held solved | Familiar solved | Both exits solved | Held return |
|---|---:|---:|---:|---:|---:|---:|
| Learned | 1,536 | 1,536 | 1,536 | 1,536 | 1,536 | 153.6 |
| Fixed shutter | 1,536 | 1,536 | 1,536 | 1,536 | 1,536 | 153.6 |
| First unequal side scores | 948 | 682 | 682 | 694 | 504 | 68.2 |
| Exchanged write | 1,536 | 0 | 0 | 0 | 0 | 0 |
| Erased trace | 1,536 | 744 | 384 | 384 | 0 | 38.4 |

Counts are out of 1,536. The last three rows intervene on the
learned model with its weights frozen.

- **Removing wait** forced the first unequal side scores to consume
  the write. This moved 1,920 writes earlier across both sets. Only
  224 of those trials succeeded. All 1,152 trials with unchanged
  timing succeeded. Among held trials, 384 failed at the first
  corner, 204 at the second and 266 at the exit choice. This test
  changes which image supplies the side as well as the storage delay.
- **Exchanging the write** reproduced the opposite exit's input to
  the recurrent correction through the decision and reversed all
  3,072 choices. Actions before the decision stayed unchanged.
- **Erasing the stored signal** between steps preserved the incoming
  evidence. The agent reached every junction but solved only 384 held
  trials. Another 360 made the correct choice and then turned away
  from the lock.

#### Where learned acquisition failed

| Narrow replay | Learned | Fixed shutter |
|---|---:|---:|
| One bend, longer start | 384/384 | 384/384 |
| One bend, deeper approach | 288/384 | 384/384 |
| Switchback, longer start | 384/384 | 384/384 |
| Switchback, deeper approach | 384/384 | 384/384 |

Every seed missed the same eight cases. All came from the fit trained
on repeated turns, in the deeper one-bend room, when the key turn
opposed the first corner. The fixed control wrote on frame eight
(counting from zero). The learned gate made no write through the
choice. All 48 held trials in that subset took the wrong exit.
The 48 familiar trials chose correctly but turned away from the lock.
This isolates a missed acquisition. The observation that it tracks
key direction does not establish which pixel caused it.

The [execution record and checksum](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/663#issuecomment-8264477753)
cover 18,504 closed episodes, 940 teacher actions, 352,512 policy
actions, 23,040 updates, 643.39 seconds and 417,374,208 bytes of
peak sampled process RSS. Cue choice, timing, pickup and realignment
were correct in all 18,432 probe episodes, including interventions.
All 7,168 failures were timeouts. No final-layout D episodes were
used. The narrow regression and the short retention intervals limit
generalization beyond this comparison.

### Can the gate ignore where the other key appears?

[Study #666](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/666)
recovered all 96 missed acquisitions from #663. **Each of the 12 seeds
solved all 128 narrow and 256 wide replays.** The new policy took the
same actions as the previous learned policy on all 4,512 routes the
previous policy solved.

#### What changed during training

The original gate sees three features for keys one, two or three
columns away from the center of the camera. Their values pool the
left and right views. At a corner the key left behind can still be
visible. Its distance from the center can change even when the door
appears in the same place.

We cycled those three features across the 96 gate updates. Each
update starts from the same 240 TRAIN frames. Each of the three
arrangements occurs 32 times. The center key, local scene, door
pixels, previous scene and labels stay unchanged. At test time the
frozen gate uses the ordinary seven-by-seven view to wait or
write a side without a shutter.

The [matched control](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/666#issuecomment-8265788856)
is the learned gate from #663. Both arms have 400 gate parameters,
3,632 recurrent correction parameters and the same frozen cue policy.
They share seeds, initialization, 16 demonstrations per fit,
action-derived supervision and 192 correction updates. All 24
control fits reproduced their previous weights. Only the gate
weights differed between the two arms in each paired fit.

```powershell
python -B -m scripts.run_minigrid_turn_transfer --cycle-keys --describe
python -B -m scripts.run_minigrid_turn_transfer --cycle-keys --output key-cycle.json
python -B -m pytest -q tests/test_minigrid_key_cycle.py tests/test_minigrid_key_invariance.py
```

#### Recovering the missed writes

| Replay | Previous learned gate | With key cycling | Recovered |
|---|---:|---:|---:|
| Deep one-bend, narrow | 288/384 | 384/384 | 96 |
| Other narrow routes | 1,152/1,152 | 1,152/1,152 | 0 |
| Wide routes | 3,072/3,072 | 3,072/3,072 | 0 |

All 96 misses occurred after training on repeated turns, when the
key turn opposed the first corner. In the old policy the gate
waited through the decision. In the new policy it wrote the visible
side on frame eight, two actions before the choice. This recovered
48 held trials that took the wrong exit and 48 familiar trials
that turned away from the lock after choosing correctly.

**Was key position enough to change the decision?** After closing
each intact narrow episode, we scored the gate on the first view
of the final straight, holding all other features fixed. In 384
of 1,536 views an off-axis key was visible. Cycling the key features
changed the previous gate's decision in 192 of those 384 views and
the new gate's decision in zero. On all 96 misses, moving only the
outer key feature to the middle position made the old gate switch
from waiting to the correct side. This checks a decision on recorded
features. It does not establish invariance to every physical key
placement or to changes elsewhere in the scene.

#### Does the policy still use timing and memory?

| Condition | Narrow held /768 | Narrow familiar /768 | Wide held /1,536 | Wide familiar /1,536 | Total return |
|---|---:|---:|---:|---:|---:|
| Previous learned gate | 720 | 720 | 1,536 | 1,536 | 451.2 |
| Key cycling | 768 | 768 | 1,536 | 1,536 | 460.8 |
| First unequal side scores | 321 | 321 | 690 | 702 | 203.4 |
| Exchanged write | 0 | 0 | 0 | 0 | 0 |
| Erased trace | 192 | 192 | 384 | 384 | 115.2 |

The last three conditions intervene on the new model with weights
frozen. Forcing the first unequal side scores moved 3,072 writes
earlier. Only 498 of those episodes succeeded. Exchanging the side
reversed all 4,608 choices. Erasing the stored signal between steps
preserved the incoming evidence and reduced success to 25%.
With intact memory every write matched a visible door immediately
after the relevant turn, two to five actions before the choice.

The correct cue turn, timing, pickup and realignment were preserved
in all 23,040 evaluation episodes. All 10,734 failures across the
control and interventions were timeouts. The
[execution record and checksum](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/666#issuecomment-8266389236)
cover 23,112 closed episodes, 940 teacher actions, 426,240 policy
actions, 23,040 optimizer updates, 731.31 seconds and 436,023,296
bytes peak sampled process RSS.

This is a targeted regression test on the existing #663 routes.
The one-write budget, TRAIN timing labels and short memory intervals
remain. No final-layout D episodes were used.

### Does exit memory transfer to longer delays?

In [study #669](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/669),
both frozen networks used exit information correctly **up to 11 actions
after acquisition**. Each solved all 3,072 trials where the door was
visible immediately after the second turn. When the door first came
into view two moves later, neither gate stored it. Each policy then
solved only 376 of 768 trials.

#### Separating elapsed actions from distance

The [frozen protocol](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/669#issuecomment-8267968200)
uses ten new switchback groups. The agent sees the cue one or three
moves before the keys. Each group crosses left and right approaches,
both exit positions, both key orders and both cues. The training split
excludes every instance of the held turn orders and their mirrors.

Both policies use the original seven-by-seven camera and one learned
write. We reconstructed the #666 fits for both training splits and
12 seeds and verified all 48 policy hashes before testing. The
control has the same 4,032 trainable parameters beyond the frozen cue
policy and the same training budget. Only the other policy had its
off-axis key features cycled during training. Neither policy received
any new training on the test layouts.

In the six-cell returns the door is at the far edge of the camera
after the second turn. We compared bare floor with a grey tile two
cells before the decision. The tile looks the same whether it takes
one, four or six forward attempts to enter. Each blocked attempt
consumes a native action and another policy decision with an unchanged
view. The agent chooses every action itself. Removing only those
blocked attempts reproduced the normal-speed action sequence on
all 1,536 delayed trials per intact arm.

The eight-cell return uses ordinary floor. The door starts beyond
camera range. We recorded the first visible frame on the return,
the actual write and the decision separately.

```powershell
python -B -m scripts.run_minigrid_turn_transfer --exit-delay --describe
python -B -m scripts.run_minigrid_turn_transfer --exit-delay --output delay.json
python -B -m pytest -q tests/test_minigrid_delay_layouts.py tests/test_minigrid_delay_transfer.py
```

#### Transfer and memory interventions

| Return | Actions from write to choice | Key cycling | Matched control | Exchanged write | Erased trace |
|---|---:|---:|---:|---:|---:|
| Six cells, bare | 6 | 768 | 768 | 0 | 384 |
| Six cells, normal tile | 6 | 768 | 768 | 0 | 384 |
| Six cells, four attempts | 9 | 768 | 768 | 0 | 320 |
| Six cells, six attempts | 11 | 768 | 768 | 0 | 152 |
| Eight cells, bare | No write | 376 | 376 | 376 | 376 |

Each count is out of 768, split evenly between held and familiar
orders. **The two intact models produced identical episode records.**
Each solved 1,724/1,920 held trials and 1,724/1,920 familiar trials.
Eleven seeds solved 144/160 held trials each. Seed 71 solved 140.
There was no measurable advantage for key cycling on these layouts.

Both interventions used the frozen key-cycled model. On six-cell
returns the gate wrote the correct side on the first frame after
the second turn. Exchanging that write reversed every exit choice
without changing earlier actions. Erasing the stored trace between
steps left the incoming evidence intact. At the junction, the agent
attempted to move forward into the wall on 128 trials at nine actions
and 464 at eleven. This explains why erasure fell below half success
as the delay grew.

#### What failed when the door appeared later?

In all 768 eight-cell trials per intact model the door came into
view two moves into the return. The gate made no write through
the choice, even with six moves still to go when the door appeared.
The two exits in each pair produced identical inputs to the recurrent
correction and the same junction action. The agent solved one room
in 376 pairs. In the remaining eight pairs, all from seed 71, the
agent tried to go straight and solved neither. Swapping or erasing
the absent signal had no effect.

This is a failure to acquire evidence during forward motion. There
is no eight-action memory measurement in those rooms. The longest
successful delay included five blocked moves on a six-cell path.
Transfer over eleven distinct cells remains untested.

Across all 15,360 evaluation episodes, the agent chose the correct
key on time, picked it up, realigned and reached the exit junction.
All 6,472 failures were timeouts after an incorrect junction action.
The [execution record and checksum](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/669#issuecomment-8268211250)
cover 15,432 closed episodes, 940 teacher actions, 337,920 policy
actions, 23,040 optimizer updates, 610.17 seconds and 409,645,056
bytes of peak sampled process RSS. No final-layout D episodes were used.

### Can the network acquire the exit while moving forward?

In [study #672](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/672)
the new gate stored the correct side on the first visible frame
in **all 2,304 delayed trials**. The agent solved every one,
including the 768 trials from #669. The capacity-matched control
solved 1,064. Both policies preserved cue memory and pickup timing.
The new gate also made 272 premature writes in earlier wide rooms,
so it remains experimental.

#### What changed in training

In the short demonstrations, the door is already visible just after
a turn. The original gate learned to write then. Training also rewarded
waiting on the very next frame, even if the door was still visible.
That creates a problem when the first useful view comes during a
straight stretch.

We reused the same two training slots per demonstration. One shows
the exit on the correct side. The other has the same features with
the door indicators cleared and the label set to wait. Four variants
cover the view after a turn, the next forward view and a repeated
corridor view. Two variants also place exit evidence near the keys
and keep the wait label there. These are edits to TRAIN features.
We collected no extra training episodes.

Both models cycle the key distances and start from identical weights.
Each fits 400 gate and 3,632 route parameters above the frozen cue
policy, with 240 examples per update, 96 gate updates and 192 route
updates. At evaluation the gate sees the original seven-by-seven
camera and has one chance to store a side. It gets no turn signal,
distance or clock.

The [frozen comparison](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/672#issuecomment-8268462882)
uses seeds 64–75 and both training splits. Each split holds out
turn sequences and their mirrors. The eight-cell returns repeat
the earlier failure. The other four delayed groups are new, with
the first view one, four or six moves into the return. Each group
pairs opposing exits across both approach directions, key orders
and cues.

```powershell
python -B -m scripts.run_minigrid_turn_transfer --forward --describe
python -B -m scripts.run_minigrid_turn_transfer --forward --output forward.json
python -B -m pytest -q tests/test_minigrid_forward_gate.py tests/test_minigrid_forward_layouts.py tests/test_minigrid_forward_transfer.py
```

#### Acquiring the exit and using the memory

| Forward moves before first sight | Trials | New gate | Control | Exchanged write | Erased trace |
|---|---:|---:|---:|---:|---:|
| One, bare | 384 | 384 | 192 | 0 | 192 |
| One, slow tile | 384 | 384 | 356 | 0 | 20 |
| Two, bare | 768 | 768 | 376 | 0 | 376 |
| Four, bare | 384 | 384 | 120 | 0 | 120 |
| Six, bare | 384 | 384 | 20 | 0 | 20 |

The last four columns count successful episodes. Each seed solved
96/96 held trials with the new gate. The control ranged from 36 to
50. The new gate solved both exits in all 1,152 pairs. The control
did so in 176 pairs. We verified all 24 control fits against #669.
Across the two arms all route weights matched and all gate weights
differed.

Every new write in these trials immediately followed a forward
action at unchanged heading. The agent used that information six
actions later on bare floor and eleven actions later with the slow
tile. Removing five blocked attempts reproduced the bare route on
all 384 paired slow trials. The control never wrote on the first
visible frame. It wrote later in 352 slow trials and made no write
in the remaining 1,952 delayed trials.

Exchanging the stored side reversed every exit choice without
changing earlier actions. Erasing the stored trace between steps
left the incoming evidence intact. The agent then made the same
choice for both exits in each pair, solving 728/2,304 trials.

#### Where did the earlier behavior change?

| Earlier routes | Trials | New gate | Control |
|---|---:|---:|---:|
| Narrow | 1,536 | 1,536 | 1,536 |
| Wide | 3,072 | 2,800 | 3,072 |
| Immediate six-cell returns | 3,072 | 3,072 | 3,072 |

All 272 losses came from switchbacks with a two-cell lateral
passage. **A real door was visible before the agent reached the
keys.** The side in that early view was opposite the side needed
at the final junction. The gate spent its only write on the initial
frame in 144 episodes and on frame four in 128. The control waited
until after the second turn. The new policy missed that turn in
142 episodes and chose the wrong exit in 130. Every seed lost
16 held trials here. The other 80 losses were on familiar orders.

Across 9,984 intact trials per arm the new gate gained 1,240
successes and lost 272, finishing at 9,712 versus 8,744. All
24,576 evaluation episodes, including interventions, preserved the
correct cue turn, pickup timing, realignment and first corner.
Changing either the cue or the key order reversed the pickup
direction. A useful next test is whether the gate can distinguish
an early glimpse from evidence in the final approach.

The [execution record](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/672#issuecomment-8268842008)
covers 24,648 closed episodes, 940 teacher actions, 525,312 policy
actions, 23,040 updates, 896.30 seconds and 448,442,368 bytes peak
sampled process RSS. All 5,392 failures timed out. No final-layout
D episodes were used.

### Can the gate ignore a misleading early glimpse?

**The balanced gate solved all 11,520 trials, 960 per seed.** It
recovered the 272 misses from #672 and another 528 at intermediate
cue delays. On every previously successful trial the complete episode
record matched the original policy on the same schedule. The gate
still acquired the exit during forward movement on the first frame
where it came into view.

#### Teaching the gate to wait

The [frozen study](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/675#issuecomment-8269252830)
reconstructed the #672 forward policy as the control. Both models
start from the same weights and fit 400 gate and 3,632 route
parameters above the frozen cue policy. Both use 16 short TRAIN
demonstrations per split, 240 examples per update, 96 gate updates
and 192 route updates.

We changed two examples in three of the four training variants.
In the views at the cue and the key branch, we copied the door
columns from the same demonstration's later approach. The label
remained *wait*. In two variants we also copied the corridor walls
beside the agent and varied the previous view. These synthetic
examples preserve the empty cell under the agent before pickup.
The online gate still has one write, the original seven-by-seven
camera and no explicit pickup or timing rule.

We tested both training splits and seeds 64–75. Each split holds
out complete turn orders and their mirrors. In the two-cell
switchbacks, the camera can see a door before the agent reaches
the keys. A door near the center of the room appears on the
opposite side of the agent after the crossing. We recorded the
visible columns through the decision after closing each episode.
The original cue delays were one and six moves. Four new groups
fill in delays of two through five moves. Each delay covers both
approach directions, both exits, both cues and both key orders.

#### Why waiting alone failed

In [#675](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/675#issuecomment-8270102635),
the early examples eliminated all 800 premature writes. They also
made the network miss useful evidence. On two-cell crossings it
made no write in 576 trials, solving 240 of those by choosing the
same action for opposing exits. Of the 272 original misses, only
184 recovered with a correct write. Another 37 succeeded without
one. On forward approaches it missed the write in 480 trials and
wrote late in 32. Overall performance fell to 9,212/11,520.

Each short demonstration has one write and fourteen waits. In
[study #677](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/677#issuecomment-8270160283)
we gave that write the same total weight in the cross-entropy loss
as all fourteen waits together. Both models received exactly the
same examples and labels as the #675 distractor model. Only the
loss weights changed. The unweighted control reproduced all 24
fits and all 11,520 intact episode records from #675.

#### Results on the same routes

| Route | Trials | Original forward | Early examples | Early examples and balanced loss |
|---|---:|---:|---:|---:|
| Two-cell switchbacks | 2,304 | 1,504 | 1,968 | 2,304 |
| First sight during forward travel | 2,304 | 2,304 | 1,816 | 2,304 |
| Other wide passages | 2,304 | 2,304 | 1,760 | 2,304 |
| Narrow passages | 1,536 | 1,536 | 1,240 | 1,536 |
| Immediate six-cell returns | 3,072 | 3,072 | 2,428 | 3,072 |
| **All intact trials** | **11,520** | **10,720** | **9,212** | **11,520** |

The first comparison added four cue delays to #672. The second
reused the full schedule. It measures recovery on known layouts.
The turn orders held out of training accounted for 5,760 trials.
All 24 balanced route networks matched the original forward route
weights. The learned acquisition gates changed.

In every two-cell crossing the balanced gate ignored the early
glimpse and stored the correct side immediately after the second
turn. It used that information two actions later. In 1,152 trials
the door had appeared on the opposite side before pickup. In the
forward acquisition trials the write followed a forward action
with no heading change. The delay to the choice was six actions
in 1,920 trials and eleven in 384, including five blocked moves.

Exchanging the stored side reversed all 4,608 tested choices and
left every earlier action unchanged. Erasing the trace between steps
made the agent choose the same action for opposing exits. It solved
1,152/2,304 two-cell crossings and 728/2,304 forward trials. On 848
forward trials it tried to move straight into the wall.

Both studies preserved the correct cue turn, pickup timing,
realignment and first corner on all 32,256 probes apiece, including
the interventions. Changing either the cue or key order reversed the
pickup direction. All failures timed out, 10,278 in the first study
and 9,644 in the second. In the second study all failures were in
the unweighted control or memory interventions.

#### Reproduction and costs

```powershell
python -B -m scripts.run_minigrid_turn_transfer --distractors --describe
python -B -m scripts.run_minigrid_turn_transfer --distractors --output distractors.json
python -B -m scripts.run_minigrid_turn_transfer --balanced --describe
python -B -m scripts.run_minigrid_turn_transfer --balanced --output balanced.json
python -B -m pytest -q tests/test_minigrid_distractor_gate.py tests/test_minigrid_distractor_transfer.py tests/test_minigrid_early_layouts.py tests/test_minigrid_balanced_gate.py tests/test_minigrid_balanced_transfer.py
```

Each run closed 32,328 episodes and used 940 teacher actions,
667,392 policy actions and 23,040 updates. The first took 1,283.85
seconds with 488,480,768 bytes peak sampled process RSS. The
[balanced comparison](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/677#issuecomment-8270804377)
took 1,020.70 seconds with 488,615,936 bytes peak sampled process
RSS. Neither study used final layout D or promoted a model.

### Can the gate ignore a decoy and acquire the exit later on the same route?

The frozen balanced policy solved **3,072/3,072 trials with a decoy**
across 12 seeds. It waited for the real exit, stored its side on
the first visible frame and used it six actions later. The
capacity-matched control solved 2,432/3,072. Both models ignored
the decoy. Their performance gap was just as large with a bare wall.

#### What the agent saw

[Study #680](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/680)
combined two challenges previously tested on separate routes. Each
new switchback had three versions. One had a wall beside the approach
to the keys. The others replaced a wall cell on the left or right
with a locked grey door one step before the key branch. Neither
task key could open that door. Its side was independent of the real
exit. The decoy was visible on every frame before the key branch.

After three or four forward moves the agent had to turn toward the
key matching the initial cue. After pickup it had to negotiate two
corners separated by a two-cell crossing. The real exit started
outside the original seven-by-seven camera. On seven-cell returns
it appeared after one forward move into the return. On nine-cell
returns it appeared after three. The time **before** first sight
varied. The interval from first sight to choice stayed at six actions.

The [frozen protocol](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/680#issuecomment-8272106277)
crossed these conditions with both approach directions, both exit
sides and both key orders, giving 96 unseen layouts. Each was tested
with both cues, both training splits and seeds 64–75. An initial
synthetic check rejected a proposed 28-action route. The final
layouts require 23–26 actions and preserve the existing ceiling.

We reconstructed the two #677 policies from the same short training
demonstrations. Both fit 4,032 parameters above the frozen cue policy
with 96 gate and 192 route updates. The control used the same early
distractor examples with unweighted loss. We verified both sets of
policy hashes before opening the new probes. All 48 fit records
matched #677. Neither model learned from these rooms.

#### Successes and memory interventions

| Early view relative to final choice | Trials | Balanced | Unweighted | Exchanged write | Erased trace |
|---|---:|---:|---:|---:|---:|
| Bare wall | 1,536 | 1,536 | 1,216 | 0 | 616 |
| Decoy on the same side | 1,536 | 1,536 | 1,216 | 0 | 616 |
| Decoy on the opposite side | 1,536 | 1,536 | 1,216 | 0 | 616 |

On decoy routes each seed solved 128/128 trials with held turn
orders and 128/128 with familiar orders. The control solved
1,216/1,536 in each category. Seven control seeds solved all
their decoy trials and seed 64 solved none. The balanced network
solved both exits in all 1,536 pairs. The control solved both in
1,152 pairs.

Moving or removing the decoy changed the public images but left
both policies' writes and actions unchanged. For opposite real
exits we compared hashes of the full public observations and actions
up to the frame before the exit appeared. All 9,216 pairs across
the four conditions matched.

The control never wrote prematurely. In the 3,072 decoy trials it
made 2,368 correct first-frame writes, of which 2,304 led to
success. It wrote one frame late in 64 trials and failed all 64.
It made no write in 640 trials and solved 128 of them. The results
support more reliable acquisition and use of delayed evidence with
balanced training. They show no extra benefit specific to rejecting
these decoys.

Exchanging the balanced policy's write reversed all 4,608 exit
choices without changing earlier actions. Erasing the trace between
steps left the same choice for both exits in each pair. The agent
then solved 1,848 trials and tried to move into the end wall in 912.

#### Reproduction and costs

```powershell
python -B -m scripts.run_minigrid_turn_transfer --combined --describe
python -B -m scripts.run_minigrid_turn_transfer --combined --output combined.json
python -B -m pytest -q tests/test_minigrid_combined_layouts.py tests/test_minigrid_combined_transfer.py
```

All 18,432 evaluation episodes preserved cue choice, turn timing,
pickup, realignment and both corners. Changing either the cue or
the key order reversed the pickup direction. All 8,328 failures
were timeouts after a wrong junction action in the control or the
memory interventions.

The [execution record and checksum](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/680#issuecomment-8272321533)
cover 18,504 closed episodes, 940 teacher actions, 451,584 policy
actions, 23,040 updates, 772.28 seconds and 444,145,664 bytes of
peak sampled process RSS. This test used fixed two-corner routes
and a single early decoy. It did not use final layout D.

### A decoy after pickup captures the only exit write (#683)

The same balanced network that ignored pre-key locks in #680 stored a
lock first seen **after** pickup on every trial. It then made the same
choice for both possible exits in every pair. Reaching the correct exit
on nearly half the trials concealed a complete loss of sensitivity to
the true door.

The [frozen schedule](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/683#issuecomment-8272788066)
pairs each room with a version where a grey lock replaces one wall cell
four steps across and one step south of the crossing. Synthetic checks
found a sightline from one key in two earlier designs. The final routes
put the keys four steps before the first corner, one step from the cue.
The crossing and return lengths were (4, 7), (5, 7) and (4, 8). A
five-step crossing with an eight-step return exceeded the 26-action cap.

Each of 48 layouts had both cues, with both mirrors, key orders and
exit sides represented in each geometry. We replayed the #677 training
schedule and verified all 48 fits across seeds 64–75 and both turn
splits before probing. The balanced and unweighted networks had the
same 4,032 trainable parameters, original 7×7 camera and update budget.

| Initial crossing view | Trials | Balanced | Unweighted | Exchanged write | Erased trace |
|---|---:|---:|---:|---:|---:|
| Wall | 1,152 | 1,144 | 880 | 0 | 28 |
| Lock on same side as final choice | 576 | 0 | 12 | 572 | 14 |
| Lock on opposite side | 576 | 572 | 440 | 0 | 14 |

The lock's side is relative to the camera on the crossing. The final
choice is relative to the camera after turning north. No door appeared
through pickup. The decoy appeared on frames 9–13 and disappeared by
the return. The real exit first appeared during forward movement on
frame 15 or 16, six actions before the decision. Every opposite-exit
pair had the same public observations and actions before this view
(4,608 pairs across conditions).

* On wall routes the balanced model wrote the true side at first sight
  in all 1,152 trials. Seed 71 still tried to go straight eight times.
  The other eleven seeds solved all 96 wall trials each.
* With a decoy the balanced model wrote at frame 9, twelve or thirteen
  actions before the decision. It chose the opposite side from that
  write 1,144 times and went straight eight times. Exchanging the
  write switched which half succeeded. Erasing the trace led to 1,096
  straight-ahead choices in each condition.
* Balanced success on held turn orders fell from 572/576 to 286/576.
  The familiar-order counts were identical. Within held orders the
  two training splits scored 286/288 and 0/288 on decoys. Seed 71
  solved 22/48 held decoy trials and every other seed solved 24/48.
* The unweighted control scored 250/576 held and 202/576 familiar
  decoy trials. It wrote prematurely 912 times and never wrote in
  240 trials. On walls it made 880 correctly sided first-frame writes,
  32 late writes and 240 omissions. Of the paired decoy trials the
  balanced model alone solved 132 and the control alone solved 12.

All 9,216 evaluations preserved cue selection, pickup timing,
realignment and both turns. Changing the cue or swapping the keys
reversed pickup direction. The 5,540 failures timed out after a wrong
junction action. Every success returned 0.1. This is a failure of
post-pickup exit acquisition under the tested geometry. No final D
layout was used.

```powershell
python -B -m scripts.run_minigrid_turn_transfer --post-pickup --describe
python -B -m pytest -q tests/test_minigrid_post_pickup.py
```

The [single recorded run](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/683#issuecomment-8273570889)
used 9,288 closed episodes, 940 teacher actions, 236,544 policy
actions, 23,040 updates, 431.29 seconds and 393,039,872 bytes peak
sampled process RSS. Its exclusive output invocation is in the frozen
schedule. A new invocation would repeat the work.

### Learning to wait at a crossing (#692)

On the same 1,152 lateral-lock trials as #683, a learned gate with
more visual context stored **zero decoys**. It first stored the correct
side on frame 15 or 16 during forward travel, six actions before the
decision. This restored 572 successes without losing a previous success.

The [comparison](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/692#issuecomment-8273710340)
kept the 7×7 camera, initial weights, 400 acquisition parameters, 3,632
route parameters, cue policy, examples and optimizer steps matched.
The new gate pools visible floor two or three columns from the center,
on and just beyond rows containing a lock. Those four features replace
four outer contact bits. Three existing TRAIN slots per demonstration
now contrast a write with similar views beside an open passage. The
network chooses whether to write. This comparison changes both the
features and the training examples, so it cannot isolate either effect.

| Lateral lock | #677 balanced | Junction |
|---|---:|---:|
| Premature writes | 1,152 | 0 |
| Correct writes at first true view | 0 | 1,152 |
| Success on held turn orders | 286/576 | 572/576 |
| Success on familiar turn orders | 286/576 | 572/576 |
| Pairs solving both opposite exits | 0/576 | 568/576 |

Each pair had identical public observations and actions until the true
door appeared. Replacing locks with walls left every junction write
and action unchanged. Both policies solved 1,144/1,152 wall trials.
Eleven seeds solved every junction trial. Seed 71 scored 88/96 in
each condition, going straight eight times despite the correct write.

Across the 2,304 lock and wall trials, exchanging the stored side
reduced successes from 2,288 to zero. Erasing memory left 56 successes
and 2,192 straight choices. Both intact policies solved all 1,152
early controls and 1,536 narrow trials with identical actions and
signals. All 14,592 probes preserved timed key selection, pickup,
realignment and required turns. The 5,156 failures, including the
interventions, timed out after an incorrect exit choice.

These were **known regression rooms**. All 4,992 intact balanced
trials reproduced their earlier records. The 24 paired route weight
hashes matched. No final D layout was used.

```powershell
python -B -m scripts.run_minigrid_turn_transfer --junction --describe
python -B -m pytest -q tests/test_minigrid_junction_protocol.py tests/test_minigrid_junction_gate.py
```

The [recorded run](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/692#issuecomment-8274086186)
closed 14,664 episodes, including 72 TRAIN demonstrations. It used
940 teacher actions, 338,688 policy actions and 23,040 updates in
563.69 seconds. Peak sampled process RSS was 417,280,000 bytes.

### Two distractors in unfamiliar rooms (#702)

The junction policy solved **768 of 768** trials with both an early
lock and a crossing lock. The capacity-matched balanced policy solved
384. Every seed scored 64/64 versus 32/64. Both policies had 4,032
parameters in the gate and route heads together. All 48 reconstructed
models matched the #692 weights before evaluation.

In 48 new switchbacks, the first lock appeared before key selection
on frame 0 and could reappear when the agent faced the key. The
second appeared after pickup on frames 10–14. The true exit first
appeared on frame 16, after a forward step along the return passage.
The agent had to use that information six actions later.

| Probe condition | Balanced successes | Junction successes |
|---|---:|---:|
| Both locks, held turn orders | 192/384 | 384/384 |
| Both locks, familiar turn orders | 192/384 | 384/384 |
| Crossing lock alone | 192/384 | 384/384 |
| Early lock alone | 768/768 | 768/768 |
| Neither lock | 384/384 | 384/384 |

With both locks, the control stored the crossing lock on every trial.
It made the same choice for both exits in each pair, solving every
held order after training on alternating turns and none after training
on repeated turns. The junction gate waited until frame 16 and stored
the correct side in every condition. Replacing either distractor with
a wall left every junction action and write unchanged.

Across all six groups, swapping the stored side reversed all 2,304
junction decisions and left zero successes. Erasure left 120 successes,
including no pairs with both exits solved. All 9,216 probes preserved
cue-dependent key choice, pickup timing, realignment and both bends.
All 5,064 failures timed out after an incorrect exit decision.

This tests a new combination of geometry and distractors with the
same 12 model seeds. The earlier seed 71 errors in #692 stand.
The [frozen comparison](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/702#issuecomment-8274171986)
excluded final D. The [run](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/702#issuecomment-8274486505)
took 424.35 seconds and peaked at 394,866,688 bytes sampled process RSS.
It closed 9,288 episodes with 940 teacher actions, 239,616 policy actions
and 23,040 updates.

```powershell
python -B -m scripts.run_minigrid_turn_transfer --two-decoys --describe
python -B -m pytest -q tests/test_minigrid_two_decoy_layouts.py tests/test_minigrid_two_decoy_transfer.py
```

### Learning from sampled rewards after four demonstrations (#705)

Neither recurrent policy solved B or C_train. **All 64 sampled B
episodes and 63 of 64 C_train episodes returned zero** for the learning
policy. Its one remaining C_train attempt earned a penalty. That left
only one gradient update across those two stages.

For each seed from 76 through 79, a 4,647-parameter GRU received 96
Adam updates on four A demonstrations, two successful and two negative.
Both arms started from those weights. They sampled from all seven
actions with paired random draws and no subsequent demonstrations or
replay. REINFORCE used discounted returns with gamma 0.95 and SGD at
0.05. The frozen control took the same steps at rate zero.

| TRAIN stage | Frozen successes | REINFORCE successes | Frozen return | REINFORCE return |
|---|---:|---:|---:|---:|
| First A | 61/64 | 57/64 | 27.11875 | 24.14375 |
| B | 0/64 | 0/64 | 0 | 0 |
| C_train | 0/64 | 0/64 | −2 | −1 |
| Return to A | 60/64 | 60/64 | 28.625 | 27.56875 |

On greedy evaluation, both arms solved A on all eight trials before
training and after every stage. Both scored 16/32 on the current room,
16/40 on old rooms and 0/24 on upcoming rooms. The successes all came
from A. Final E and F were excluded from fitting but familiar from
earlier development. Each arm solved 8/8 E and 2/8 F. On F, REINFORCE
gained one success at seed 78 and lost one at seed 77, with one penalty.
Total greedy returns were 24.575 frozen versus 23.575 learning across
136 probes each. The study found no benefit from reward updates.

The [protocol](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/705#issuecomment-8274289222)
kept D sealed. The [recorded run](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/705#issuecomment-8274514349)
closed all 788 episodes. It used 32 teacher actions, 6,420 sampled actions,
3,648 greedy actions, 384 warm updates and 512 SGD steps in 14.31 seconds.
Peak sampled process RSS was 342,142,976 bytes.

```powershell
python -B -m scripts.run_minigrid_on_policy --describe
python -B -m pytest -q tests/test_minigrid_on_policy.py tests/test_minigrid_on_policy_runner.py
```

### Replay the recorded reward comparison without Torch (#721)

```powershell
circadian-reward-replay
circadian-reward-replay --episode 2
circadian-reward-replay --episode 788 --json
```

The base wheel includes all 788 recorded trajectories from #705.
The first command checks the outcomes of all 10,100 actions and prints
scores. Episode 2 shows what happens when the teacher uses the wrong
key. The JSON view includes greedy results in each room after each stage.
The [replay guide](../examples/minigrid_reward_replay/README.md) gives
the episode order, provenance and inspection limits.
The replay reconstructs movement in unrotated coordinates. It runs no
policy, simulator or training and supplies no new transfer evidence.

### Fresh reward study after recorded replay

`--describe` above prints the plan from the current checkout using the base
dependencies. It opens no rooms. For a separately authorized **new study**,
use a prepared Python 3.11+ checkout environment with the
[`native` and `minigrid` extras](../pyproject.toml) (`.[native,minigrid]`).
The runner needs Windows or Linux process RSS sampling and one Torch CPU
thread. The [#721 installation check](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/721#issuecomment-8277063658)
covered offline replay. [#733](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/733)
subsequently extended the training source. Record the exact revision and
environment for any new report.

The [#705 protocol](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/705#issuecomment-8274289222)
allowed one run, which has finished. Secure a separate budget covering
788 resets, up to 12,608 steps, 384 warm updates and 512 reward steps.
The runner checks a 600-second cooperative limit, 1 GiB sampled process RSS
and an 8 MiB report limit. Include setup costs and any host admission rules
in the new plan.

**Only after approval**, use PowerShell from the checkout root with the
prepared environment active. Choose a unique file in an existing directory
outside the checkout. This Windows example uses the project's D: admission
wrapper and temporary directory. On other hosts, apply the approved resource
limits to the same Python module and use the approved output path.

```powershell
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = '1'
$env:TEMP = $env:TMP = 'D:/Dev/_Temp'
$python = (Get-Command python.exe).Source
& 'D:/Codex/DevGuard-20261227/dg.cmd' run --gib 1 -- $python -B `
    -m scripts.run_minigrid_on_policy --output "D:/Dev/_Temp/fresh-reward-study.json"
```

This starts live MiniGrid simulation and CPU training. Omitting both
`--color-exchange` and `--matched-history` selects the original four-seed
design. Teachers collect fresh A demonstrations. Exclude the bundled replay
and all development probes from training and model selection. Keep D sealed.

The [runner](../scripts/run_minigrid_on_policy.py) reserves the output before
work and refuses an existing file. Check the runner's exit code and JSON
`status`. Exit 0 with `complete` means the study finished, regardless of scores.
Exit 1 with `incomplete` keeps available work and a reason, withholding
aggregate scores. A write or report size failure can leave an empty file.
Keep failed outputs and logs. Stop without an automatic retry.

### Does exchanging all colors during demonstration training help? (#713)

**The two exchanged policies each finished with 2/8 A successes. Both
ordinary policies finished with 8/8.** No arm solved B. On C_train the
exchanged REINFORCE policy went from 3/8 immediately before its own
stage to 1/8 afterward. The exchanged frozen control stayed at 2/8.
An occasional success on the swapped layout did not establish reliable
cue use. The default training path remains unchanged.

A follow-up check of the recorded greedy traces compared the two cue
colors at each checkpoint for A and C_train. In all 80 exchanged pairs
the first five actions were identical across cues. All 80 ordinary pairs
differed at the third action. These are repeated observations across four
seeds, two update settings, two rooms and five checkpoints. They describe
actions and cannot determine whether the hidden state retained the cue.

The [frozen protocol](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/713#issuecomment-8274602598)
paired two fits from the same 4,647-parameter GRU initialization for each
seed. Both used the same two correct and two negative A demonstrations.
The second fit exchanged blue and red across whole sequences on alternate
Adam updates. Each fit saw 32 positions per update for 96 updates. The
exchange included the swapped association during training, so these
results do not measure zero-shot transfer. Each fit then forked into
zero-rate and 0.05 REINFORCE controls with matched sampling draws,
discount 0.95 and all seven actions available.

| Warm fit | Online rule | TRAIN wins / penalties / zeros | TRAIN return | Greedy wins / penalties / zeros | Greedy return |
| --- | --- | --- | ---: | --- | ---: |
| Ordinary | Frozen | 120 / 2 / 134 | 57.13750 | 48 / 0 / 88 | 23.70000 |
| Ordinary | REINFORCE | 119 / 3 / 134 | 55.64375 | 48 / 0 / 88 | 23.70000 |
| Exchanged | Frozen | 42 / 47 / 167 | −26.26250 | 23 / 22 / 91 | −11.03750 |
| Exchanged | REINFORCE | 42 / 49 / 165 | −28.26250 | 27 / 27 / 82 | −13.66875 |

TRAIN counts below are wins per 16 sampled episodes in A, B, C_train
and A return. Greedy counts are wins out of two before online training
and after each of those stages. B was zero at every checkpoint.
The last column gives the two final development probes per room.

| Seed | Warm fit | Online rule | TRAIN | Greedy A | Greedy C_train | E F |
| ---: | --- | --- | --- | --- | --- | --- |
| 80 | ordinary | frozen | 16 0 0 15 | 2 2 2 2 2 | 0 0 0 0 0 | 2 0 |
| 80 | ordinary | reinforce | 16 0 0 15 | 2 2 2 2 2 | 0 0 0 0 0 | 2 0 |
| 80 | exchanged | frozen | 7 0 6 3 | 1 1 1 1 1 | 0 0 0 0 0 | 1 0 |
| 80 | exchanged | reinforce | 7 0 6 2 | 1 1 0 1 1 | 0 1 0 0 1 | 1 0 |
| 81 | ordinary | frozen | 14 0 0 16 | 2 2 2 2 2 | 0 0 0 0 0 | 2 0 |
| 81 | ordinary | reinforce | 14 0 0 16 | 2 2 2 2 2 | 0 0 0 0 0 | 2 0 |
| 81 | exchanged | frozen | 4 0 3 1 | 1 1 1 1 1 | 0 0 0 0 0 | 1 0 |
| 81 | exchanged | reinforce | 5 0 6 1 | 1 1 1 1 0 | 0 1 1 1 0 | 0 0 |
| 82 | ordinary | frozen | 16 0 0 15 | 2 2 2 2 2 | 0 0 0 0 0 | 2 0 |
| 82 | ordinary | reinforce | 16 0 0 13 | 2 2 2 2 2 | 0 0 0 0 0 | 2 0 |
| 82 | exchanged | frozen | 4 0 3 4 | 0 0 0 0 0 | 1 1 1 1 1 | 0 1 |
| 82 | exchanged | reinforce | 3 0 2 4 | 0 1 1 0 1 | 1 1 1 0 1 | 1 0 |
| 83 | ordinary | frozen | 13 0 0 15 | 2 2 2 2 2 | 0 0 0 0 0 | 2 0 |
| 83 | ordinary | reinforce | 14 0 0 15 | 2 2 2 2 2 | 0 0 0 0 0 | 2 0 |
| 83 | exchanged | frozen | 2 0 2 3 | 0 0 0 0 0 | 1 1 1 1 1 | 0 0 |
| 83 | exchanged | reinforce | 2 0 2 2 | 0 1 1 0 0 | 1 1 1 0 0 | 0 0 |

The [complete run](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/713#issuecomment-8275294222)
closed 1,572 episodes. It used 32 teacher, 13,262 sampled and 7,248
greedy actions, 768 Adam and 1,024 SGD steps. Of 256 SGD steps per
learning arm, 122 changed ordinary weights and 91 changed exchanged
weights. Neither frozen control changed. Wall time was 28.256 seconds
and sampled process RSS peaked at 346,681,344 bytes. D remained sealed.

```powershell
python -B -m scripts.run_minigrid_on_policy --color-exchange --describe
```

### Can the network use the cue without sacrificing turn timing? (#733)

**All four seeds solved both cues in both A and C_train after returning
to A with the GRU-context model.** This held with and without online
learning. The running-total model also achieved 4/4 frozen, falling
to 3/4 with online updates. The primary result gives no evidence that
reward updates improved joint recall.

Both models multiply current features by a 12-value history and learn
the same 1,008 additional weights, for 5,655 trainable parameters each.
The control uses the first 12 units of the previous GRU state. The
association model carries 12 additional running totals of earlier public
features. Both received the validated alternating color exchange from
#713. Parameter counts and sampling schedules match. State storage
differs. Swapped associations were present in demonstration training.

Across five checkpoints, all four arms chose the correct key on time in
all 80 greedy A and C_train episodes per arm. Seed 84's association model
with reward updates failed twice on blue C_train after picking up the
right key. It approached the door and kept walking forward without
toggling it. The shorter B approach exposed a separate timing difference.

| History and update | A and C at return | Correct on-time B turn | B wins | TRAIN wins / penalties / zeros | TRAIN return | Greedy wins | Greedy return |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| GRU frozen | 4/4 | 35/40 | 35/40 | 231 / 3 / 22 | 110.94375 | 129/136 | 63.30000 |
| GRU REINFORCE | 4/4 | 38/40 | 38/40 | 247 / 0 / 9 | 121.84375 | 130/136 | 63.90625 |
| Totals frozen | 4/4 | 0/40 | 10/40 | 194 / 2 / 60 | 92.43750 | 98/136 | 45.01250 |
| Totals REINFORCE | 3/4 | 3/40 | 5/40 | 187 / 3 / 66 | 87.98125 | 92/136 | 44.58125 |

Every on-time B turn chose the correct key. The other 12 B wins
required 15 actions each. No greedy episode incurred a penalty.
On B, GRU-context REINFORCE rose from 7/8 to 8/8 during its own
stage, while its final F score was 4/8 versus 6/8 frozen.

The TRAIN column counts sampled wins out of 16 in A, B, C_train and
A return. The two greedy columns count wins out of two before those
stages and after each. A was 2/2 throughout. E and F were probed only
at the end. These are repeated observations on four seeds.

| Seed | History | Online rule | TRAIN | Greedy B | Greedy C_train | E F |
| ---: | --- | --- | --- | --- | --- | --- |
| 84 | gru_context | frozen | 16 11 15 15 | 2 2 2 2 2 | 2 2 2 2 2 | 2 2 |
| 84 | gru_context | reinforce | 16 15 15 14 | 2 2 2 2 2 | 2 2 2 2 2 | 2 1 |
| 84 | association | frozen | 15 4 16 15 | 0 0 0 0 0 | 2 2 2 2 2 | 2 0 |
| 84 | association | reinforce | 15 2 12 13 | 0 0 0 0 0 | 2 2 2 1 1 | 2 0 |
| 85 | gru_context | frozen | 16 10 16 16 | 2 2 2 2 2 | 2 2 2 2 2 | 2 1 |
| 85 | gru_context | reinforce | 16 15 16 16 | 2 2 2 2 2 | 2 2 2 2 2 | 2 1 |
| 85 | association | frozen | 16 0 16 16 | 0 0 0 0 0 | 2 2 2 2 2 | 2 0 |
| 85 | association | reinforce | 16 0 16 16 | 0 0 0 0 0 | 2 2 2 2 2 | 2 0 |
| 86 | gru_context | frozen | 16 10 16 16 | 1 1 1 1 1 | 2 2 2 2 2 | 2 2 |
| 86 | gru_context | reinforce | 16 14 16 16 | 1 1 2 2 2 | 2 2 2 2 2 | 2 1 |
| 86 | association | frozen | 15 1 16 16 | 1 1 1 1 1 | 2 2 2 2 2 | 2 0 |
| 86 | association | reinforce | 15 2 16 16 | 1 0 1 1 1 | 2 2 2 2 2 | 2 1 |
| 87 | gru_context | frozen | 15 12 16 15 | 2 2 2 2 2 | 2 2 2 2 2 | 2 1 |
| 87 | gru_context | reinforce | 16 15 16 15 | 2 2 2 2 2 | 2 2 2 2 2 | 2 1 |
| 87 | association | frozen | 15 1 16 16 | 1 1 1 1 1 | 2 2 2 2 2 | 2 0 |
| 87 | association | reinforce | 15 2 15 16 | 1 0 0 0 0 | 2 2 2 2 2 | 2 0 |

The [protocol](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/733#issuecomment-8275447382)
kept timing out of the policy and D sealed. The
[single CPU run](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/733#issuecomment-8275476257)
closed 1,572 episodes with 32 teacher, 10,351 sampled and 5,648 greedy
actions. It used 768 Adam updates and 1,024 SGD steps in 27.17 seconds
with 345,690,112 bytes peak sampled process RSS. The ordinary training
default remains unchanged.

```powershell
python -B -m scripts.run_minigrid_on_policy --matched-history --describe
```
