# What the delayed-cue circuit demonstrated

The fixed circuit reached six of eight development goals. **Randomly rewiring
the same number of links reached all eight.** The dense, memoryless and official
Neural Circuit Policy (NCP) references each reached four. These are the
recorded results for one seed and one split. They establish a working feedback
loop. On these tasks the structured wiring lost to its matched control.

This guide maps the R9.1 and R9.2 criteria in [the circuit tracker](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/28)
to the [original functional case](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/558)
and [the separate NCP comparison](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/560).
The [reference guide](sensorimotor-reference.md) records the scores and wheel
identity. It lists the package comparison as separate work in the original
section. The subsequent LTC section reports that comparison.

## R9.1 — What counts as behavior?

The target is a functional controller on the five positions of
[LineNavigation](../src/core/line_navigation.py#L17-L48). The agent has to
remember a signed instruction while stationary, then move to the indicated
endpoint with at most six actions. Success requires reaching the goal in the
simulator. It yields one unit of reward there and zero on other steps.

The [protocol description](../src/adapters/line_sensorimotor.py#L13-L61)
defines one tick as one observation, including passive delay. An episode
starts with zero recurrent state. The fixed reference uses discrete-time
float64 tanh units. The optional native comparator uses one numerical elapsed
unit per observation. Neither clock specifies biological time. The named
circuit is an abstract delayed-cue controller. This target supplies no evidence
for a particular animal, measured neural parameters, whole-organism fidelity,
consciousness or behavior at larger scales.

## R9.2 — How does the loop close?

| Role | What reaches the next stage | Source |
| --- | --- | --- |
| Sensory input | The first observation gives position divided by two, the goal sign and zero motion. The next four or six development observations hold position with zero cue and motion. | [Public prefix](../src/adapters/line_sensorimotor.py#L127-L129) |
| Integration | Three tanh signals feed eight integrators. Each integrator sums the current sensory projection and the previous state projection, then applies tanh. The successor persists across ticks in that episode. | [State reset and transition](../src/adapters/line_sensorimotor.py#L71-L80) and [update equations](../src/adapters/line_sensorimotor.py#L119-L124) |
| Command | Four tanh command units each combine one integrator and a second weighted by 0.35. Their four outputs feed the fitted motor score. | [Command map](../src/adapters/line_sensorimotor.py#L113-L124) |
| Motor and feedback | A positive score prefers right, otherwise left. The simulator's legal action set forces the sole alternative at a blocked boundary. After a nonterminal step with another action available, the next input contains the new normalized position, zero cue and the measured change in normalized position. | [Closed loop](../src/adapters/line_sensorimotor.py#L181-L225) and [action legality](../src/core/line_navigation.py#L27-L48) |

For delay `d`, the first decision reads the state after the cue and `d` passive
observations. The last passive tick supplies the command used for that decision.
Each subsequent motion changes what the circuit sees. The goal sign identifies
the endpoint completely because the only goals are −2 and +2. The teacher can
inspect the private simulator goal to choose labels. The controller receives
the sign once, and later public observations omit the goal field. The simulator
uses the goal for termination and reward.

The [training path](../src/adapters/line_sensorimotor.py#L132-L178) uses six
episodes starting at zero with both goals and delays 1, 2 and 3. All 12 teacher
actions become signed targets. Each arm fits four motor coefficients and an
unpenalized bias with ridge 0.01 on the coefficients. Cue and passive-only rows
update state without adding labels. The [evaluation loop](../src/adapters/line_sensorimotor.py#L261-L297)
fits all active heads before development, then crosses starts −1 and +1, both
goals and delays 4 and 6. Every arm gets eight development episodes. A terminal
step ends the episode immediately. Otherwise the sixth action ends it.

## What the comparisons control

| Reference | Active recurrent or native internal links | Goals reached | Real steps |
| --- | ---: | ---: | ---: |
| Structured tanh | 16 | 6/8 | 26 |
| Randomly rewired tanh | 16 | 8/8 | 16 |
| Dense tanh | 64 | 4/8 | 36 |
| Tanh without recurrence | 0 | 4/8 | 28 |
| Official NCP with an LTC solver | 20 | 4/8 | 32 |

The first four rows share fixed input and command maps, eight integrators,
the same training recipe and the same action rule. The [structured matrix](../src/adapters/line_sensorimotor.py#L97-L116)
has a 0.72 self-link and a 0.12 next-unit link per row. Seed 28 selects
separate row and column permutations for rewiring. This preserves two inputs
and two outputs per unit and the weight multiset. It can move self-links. The
dense recurrent matrix has the same absolute row sum of 0.84. The ablation
zeros every recurrent link. All four use dense NumPy storage even where most
entries vanish. Active edge counts cannot establish a storage or speed benefit.

The [official adapter](../src/adapters/line_sensorimotor_ncp.py#L12-L63)
uses the released `ncps` 1.0.1 CPU Torch LTC port with wiring and Torch seed
28. Four inter units, four command units and four native motor units produce
four values for the same five-coefficient readout. Its native state width is
12 with seven sensory edges, 20 internal edges and 950 frozen parameters.
The [inference and receipt path](../src/adapters/line_sensorimotor_ncp.py#L72-L112)
checks state/output shape, finite values, native parameter stability and the
caller's Torch RNG. The published protocol records six solver unfolds and a
unit tick. Construction checks installed version and CPU runtime. The
[wheel pin](sensorimotor-reference.md#L37-L42) records the expected package
identity. The constructor does not rehash the installed wheel.

The fifth row uses the same tasks, legal actions, head fitting rule and
development scoring in a separate invocation. [PR #561](https://github.com/OptimumAF/Circadian-Predictive-Coding/pull/561)
reports reusing the earlier outcomes. The model class, wiring, widths, solver
and internal precision all change together. This supports a common-task
reference comparison. A topology-only explanation would require matched
dynamics. Sparse and dense storage performance and robustness across seeds
remain open.

## How to check the record

| Evidence | Scope and qualification |
| --- | --- |
| [#558 protocol](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/558) and [#559 results](https://github.com/OptimumAF/Circadian-Predictive-Coding/pull/559) | One fixed CPU case, one thread, 20 s, 256 MiB sampled RSS and 1 MiB output limits. The PR reports 21 focused software checks. The [fixtures](../tests/test_line_sensorimotor.py#L13-L78) cover degree, cue retention, later goal isolation, observed motion and the description path. |
| [#560 protocol](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/560) and [#561 results](https://github.com/OptimumAF/Circadian-Predictive-Coding/pull/561) | One CPU case, 30 s, 512 MiB sampled RSS and 1 MiB output limits. Caps of 24 native TRAIN ticks, 100 development ticks and 48 development steps. The PR reports 24 focused software checks. [The adapter tests](../tests/test_line_sensorimotor_ncp.py#L13-L66) use a fake circuit for reset and sharing checks. The [later type-check correction](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/560#issuecomment-7397351682) preserved the original experiment and recorded seven focused passes. |
| [#580 integration](https://github.com/OptimumAF/Circadian-Predictive-Coding/pull/580) | [#559 landed as c5b407e7](https://github.com/OptimumAF/Circadian-Predictive-Coding/commit/c5b407e78f44a231858aafda83354cc38a5885d8) and [#561 as 01caa1d1](https://github.com/OptimumAF/Circadian-Predictive-Coding/commit/01caa1d1c50539112fe99f90a602fc9ac2fee2d4). The [integration receipt](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/18#issuecomment-7397528572) records the owner-authorized exception for pending checks and independent approval. |

The tracked table and PR summaries support the recorded aggregate outcomes.
The linked issue comments do not expose complete per-episode reports or
sampled resource logs. Treat the caps as protocol limits. The reported software
suite counts overlap. No fixed case was repeated for this audit.

R9.1 has a specified target, timing rule, model and observable criterion.
R9.2 has the closed loop and each named reference under the shared task
contract. Evidence for these two requirements ends at this development split.
Multi-seed evidence, final evaluation, native recurrent learning, biological
replication, larger-scale behavior and the full G9 decision remain separate.
