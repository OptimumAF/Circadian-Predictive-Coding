# Which R6 integrations should continue?

Keep the two world-model fixtures as regression controls. Defer native
vision-language-action (VLA) and image-generation updates. The
[selection rule](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/25) permits keeping a useful diagnostic.
**G6 remains open.** A native-objective comparison in an additional family
must show transfer or a scoped lack of benefit. Missing admission evidence
cannot answer that question.

The [original review](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/857) used tracked reports and issue receipts
at `b8749b35`. This [R6.8 reconciliation](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/961)
includes the later cache clarification and synthetic action checks.
The [runtime](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/22), [simulation](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/23)
and [external-model](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/24) trackers govern G3 and the relevant
working G4/G5 integration. A bounded robot baseline and a working routing
head support specific controls. The [installed game qualification](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/96)
and [R5.3-B](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/24) retain separate failures. The game timed
out. R5.3-B spent 132 pairs against a cap of 128.

## Decision matrix

| Family | Decision | Evidence required to expand |
| --- | --- | --- |
| Frozen V-JEPA 2 | Keep feature identity and action checks | Require a clear downstream gain. The frozen dynamics test requires both errors to fall. |
| LineNavigation | Keep diagnostics and direct rules | Beat the direct rule on simulator outcomes with storage and work charged. |
| [VLA](#vision-language-action-policy) | Defer R6.5 | Verify the native policy, rights and retained control performance. |
| [Image generation](#sequential-image-generation) | Defer R6.6–7 | Establish licensed baselines before testing consolidation and its retention limits. |

## Frozen visual prediction and coordinate control

**[Frozen V-JEPA 2](vjepa2-world-models.md).** Keep cache identity and
same-state action sensitivity checks. Signed RGB displacement scored 4/4 against
3/4 for pooled features. Conditioning lowered one-step error but increased
recursive error. Stop expanding this motion readout and mean residual.
[#552](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/552) consumed its single attempt after four cached fits,
before a fresh forecast. Its score is unknown. The five invocations,
including that failure, used 126.494 host seconds and 71.900 download seconds
(198.394 combined). The runs recorded 33 encoder forwards and eight fits. The
[encoder guide](../vjepa2-local-features.md)
records the checkpoint's MIT listing and verifies its pinned assets. Those
terms apply only to the reviewed component.

The [#931 clarification](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/25#issuecomment-8278092621)
marks the [cached example](../vjepa2-local-features.md#state-dependent-line-dynamics-from-saved-train-features)
as historical. The [#530 receipt](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/530#issuecomment-7393450214)
supplied the independent digest. Four fits reused twelve transitions from
ten cached TRAIN observations. The [visual ledger](vjepa2-world-models.md#observed-cost-across-five-invocations)
already includes those 48 row exposures, 4.280 host seconds and zero new
encoder calls. The later dependency check supplied no forecasts.

**[LineNavigation](line-navigation-world-models.md).** Keep action
sensitivity, short actor training and actuator reversal as failure controls.
After a common 12-step fit, 233 imagined training transitions matched the
actor trained with 233 additional simulator steps across four resets.
In a separate mismatch case the reversed-model actor had the smallest mean
forecast error on its chosen actions. It predicted progress falsely six times
and reached only 2/4 goals. Fallback reached 4/4 in twelve steps. The direct
rule solved all four in ten.

Repeating the current transition tied replay on goals. Active gating worsened
gain error against neutral gating. Hidden switches dropped success to 0/2.
Two stored models recovered after one label, tying a single stored gain.
Retain the cheaper control and archive the added gate and routing machinery
for this task.

The [cost ledger](line-navigation-world-models.md#cost-ledger) records
**351 calibration or training steps across eight studies**. Six complete
rows contribute 303. The [single-model](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/556)
and [routed](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/562)
studies each add 24 shared simulator steps across three phases of eight
arrivals. Each of four learners per study used those same steps for 24
updates and 48 row exposures.

The six complete rows alone cover 347 development steps, 1,627 forecasts,
513,768 report bytes and about 1.225 seconds. The timers mix host time with
in-process time for #575. The largest observed process peak was 38,719,488 bytes.
The single-model and routed studies planned 324 and 216 development episodes
respectively. Their development steps, planner totals, elapsed time, peak
memory and report sizes remain unknown. Each protocol capped time at 30
seconds, sampled RSS at 256 MiB and report size at 2 MiB.

The actor used visible coordinates with reward and termination calculated
from position. This leaves learned latent sequences and reward prediction untested. [#802](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/802), [#831](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/831)
and [#843](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/843) add trace checks. Their synthetic software checks
supply no new performance measurements.

## Vision-language-action policy

**Defer R6.5 pending a verified checkpoint and protocol.** The
[robot baselines](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/23) satisfy bounded R4.4–5 in simulation.
The camera case went from zero to one success. Mass showed no gain and the
lighting failure incurred eight joint violations. The [private return readout](native-adaptation-workflow-20261102.md)
succeeded on three Pick cases and failed on Pick20 and Push17. In a
[separate transfer check](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/403), Pick24 failed before and after
adaptation while three familiar goals succeeded afterward. Both
[Pick23 arms](pick23-goal-bound-native-20261109.md) exhausted 50 controls
each at zero reward. The assisted case took 12.430 host seconds. The
[Push17 intervention](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/441) returned 50
controls with zero reward in 10.316 host seconds and failed its terminal
evidence gate. Its attempt is spent. These costs belong to the
state-policy studies.

The [synthetic command check](../../src/core/synthetic_action_chunks.py)
matches three arms for each of 1–16 invented cases. Each arm allows up to
16 requests of up to 16 commands each. A first-command refusal costs one
request and zero steps. The unused tail excludes that refusal.
The [Python 3.11 check stopped](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/938#issuecomment-8278312487)
after 11 passes when a fixture intended to repeat an arm supplied a valid
roster. The [remaining Python 3.14 invocation](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/938#issuecomment-8278333204)
passed 52/52 with the corrected fixture. The 3.11 attempt remains spent.
These checks cover accounting on supplied traces. Native policy performance
remains unmeasured.

The [SmolVLA source review](smolvla-source-review.md) found mismatched
action dimensions, episode padding keys and Torch requirements. Verify
the implementation and pin its code, weights, processor,
action encoding, units, bounds, stopping rule and native loss. Verify the source,
weight, observation, language and demonstration terms separately. The
[component notices](../../THIRD_PARTY_NOTICES.md) leave Panda and table
asset redistribution unresolved. Keep any proposed trial in simulation.
Compare a frozen policy, a conventional adapter and the proposed update
on matched resets and instructions. Preserve the native action loss. Use actual simulator returns,
retention on prior tasks, failures and constraint violations.
Count trained modules, parameters, updates, model calls and simulator steps.
A head-only change supports only a head-level claim.

## Sequential image generation

**Defer R6.6 before selecting a base or concepts. Hold R6.7 behind those
baselines.** The [native routing adapter](../native-choice-sequence.md)
uses a choice loss. Its 12-update projection case acquired B (2/2)
but retained A on 0/2 versus 1/2 with reset alone. The separate
[slow-teacher comparison](slow-teacher-replay-20261016.md) increased
forgetting and reduced return gains in all four arms. Preserve both
negatives when choosing controls. Neither measured image fidelity.

The [roadmap recipe](../../RESEARCH_ROADMAP.md#28-image-generation--apply-consolidation-to-adapters-not-arbitrary-neuron-surgery)
and its S13 reference leave exact base and data terms to verify. Pin a
permitted base revision. Freeze it and specify a Diffusers-compatible native
denoising or velocity objective. Establish concept rights, consent and
genuine retention anchors. Separate training
concepts and prompts from held-out ones. Fix prompt and seed lists. Require
unchanged, separate-per-concept and sequential LoRA baselines first.

Only then compare recent plus historical replay, a slow teacher and bounded
adapter-bank selection. Count all stored ranks, parameters, updates, replay,
teacher forwards and selection work. Predeclare new and old concept fidelity,
composition, prompt adherence, diversity, memorization and blind review
criteria and acceptable losses before scoring. Require new-concept gains
within all limits before expansion. Check marked synthetic replay against
genuine examples.

## Cost and execution boundary

The reviewed record contains no admitted native VLA or generation comparison.
For each deferred family, checkpoint acquisition, native updates, evaluation,
peak memory, storage and review costs are unmeasured. Charge the predecessor
work to its original family. Future totals must include setup and failed attempts.

The [permissions policy](../../RESEARCH_ROADMAP.md#34-safety-privacy-and-permissions)
and [project tracker](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/18) keep data rights separate from authority
to execute. A future case needs a scoped issue, fresh protocol and output
identity, explicit limits and applicable authorization. [#552's failed
allowance](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/552#issuecomment-7395351032) requires a new explicit
decision before any retry. Preserve spent attempts and sealed evaluations.
New cloud spend, private uploads, public release and physical actuation
require the applicable approvals. Shared-backbone updates await adapter
evidence.
