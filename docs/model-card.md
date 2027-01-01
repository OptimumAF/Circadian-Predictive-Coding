# Model Card: Circadian Predictive Coding

## Summary

Circadian Predictive Coding is an experimental family of predictive-coding-style
learners with plasticity modulated by hidden activity and scheduled structural
adaptation. The repository provides binary NumPy networks and multiclass Torch
image heads, alongside backpropagation and ordinary predictive-coding references.

"Chemical" state is a numerical proxy accumulated from mean absolute hidden
activity. "Wake" and "sleep" name training and consolidation phases; their clocks
are completed training calls and runner epochs. The optional scale named reward
uses supervised error relative to a moving baseline. These labels describe
programmed rules for supervised learning. See the
[implemented learning equations](learning-mathematics.md).

The evidence table was checked against repository commit `f45ce8e` on
2026-12-03. The [backend capability matrix](backend-capability-matrix.md)
records its earlier technical baseline. Saved results retain their individual
source and environment scopes in the [publication register](published-experiment-register.md).

## Claims supported by current evidence

| Capability | Status and measured result | Scope |
|---|---|---|
| Serve a stable actor while its shadow learner adapts | Implemented. One 24-tick ticket trace completed eight updates over 48 labeled rows and served 78 typed requests. | A fixed typed-workflow fixture with guarded publication and measured overlap. A deployment SLO remains unqualified. [Live serving evidence](live-ticket-serving.md) |
| Retain known tasks after learning a fresh task | Measured advantage for conventional joint rehearsal on one fixed MiniGrid comparison. Joint rehearsal solved 8/8 games and fresh-task-only fitting solved 2/8. Both solved 2/2 fresh-task games. | Old-game retention used known TRAIN contexts. Both private arms used the same exposure count. Computational equivalence and generalization remain unestablished. [MiniGrid native comparison](reports/minigrid-matched-all-old-native-20261031.md) |
| Acquire a previously failed task in robot simulation | The bounded nearest-memory control completed one known TRAIN19 reset in 22 controls after a delayed 22-row append. The initial A-only memory exhausted its 50-control horizon. | The case uses demonstrated training inputs and simulator dynamics. A separate reserved reset failed before and after a private append. [Memory control outcomes](taskspace-memory-control.md) |
| Translate a lower training error into robot success | Counterexample observed. The fixed 220-row neural control lowered error across seven TRAIN groups and failed all four declared closed-loop endpoints. | The original resource enforcement had a documented protocol deviation. The measured failures cover this specific configuration. [Training observations](reports/complete-b22-neural-study-20261101.md), [native endpoints](reports/complete-b22-pick-continuation-20261101.md) |
| Outperform conventional baselines through circadian mechanisms | Research hypothesis. All 105 available primary simultaneous intervals include zero. Eleven primary intervals were ineligible because observed differences had zero variance. | The original primary evidence leaves H1–H4 unresolved. Superiority, equivalence and a broad efficiency advantage remain unestablished. [Primary confirmation findings](p612-confirmation-findings.md) |
| Generalize across devices, tasks and deployment conditions | Unsupported as a general product claim. The repository contains bounded task, dataset, controller and runtime demonstrations. | Broader reliability, external deployment and release qualification require their own evidence. [Evaluation protocols](evaluation-protocols.md), [current acceptance tracker](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/18) |

### What to try first

Use the runtime to separate three questions. Did the candidate learn?
Did it keep earlier skills? Which version answered each request?
In the [live ticket trace](live-ticket-serving.md#observed-outcome-and-costs),
the original actor answered all 78 requests. Four predictions began
during training. All six legacy episodes chose the wrong workflow.
Serving the intended version says nothing by itself about the quality
of its decisions.

From the repository root with [base dependencies](../README.md#quickstart),
run these two checks offline.

```powershell
python -B -m pytest -q tests/test_actor_shadow.py::test_should_serve_complete_actor_version_while_candidate_is_partially_mutated
python -B -m scripts.replay_minigrid_on_policy --episode 788 --json
```

The first command runs two cases. A test learner pauses midway through
training or restoration. Three concurrent reads must still return the
original version and values. This checks isolation under a controlled
pause. It gives no latency or uptime guarantee.

The second command checks 10,100 recorded actions and prints a report
with 788 episodes. Inspect `trace.context` (`F-red`) and `trace.seed` (79)
for the last episode. The report reconstructs game outcomes. It cannot
reproduce the training process or establish why a policy failed.

### Which baseline to beat

In a [ticket-routing comparison](reports/ordinary-shared-joint-comparison-20261031.md),
both ordinary linear candidates saw 120 rows across 16 fits. Repeating
current examples left three of four workflows working on return to A.
Rehearsing earlier examples alongside current ones kept all four. This
single development case measured private candidates. Neither was deployed.

In a [separate synthetic study](coupled-attribution.md#matching-dense-training-work-on-aba),
the active circadian gate increased binary cross-entropy against its
neutral control in all 12 main comparisons. Backpropagation had lower
loss than predictive coding at equal dense matrix work, with 152 row
uses per phase versus 48. Exposure and elapsed time differed. These
studies answer different questions and provide no head-to-head estimate
of a circadian advantage over ordinary replay.

**Next product decision.** Keep the runtime available as research tooling.
Before proposing a pilot, use the [blank discovery worksheet](routing-discovery.md)
to ask whether a support team can
supply consented corrections with arrival times and a measurable cost
per misroute. Compare the team's current process, scheduled rehearsal
and guarded updates on the same cases. Count review time, delayed labels,
wrong routes, compute and downtime. Pursue a pilot only if the team
confirms a worthwhile improvement and can revert to its current process.
Customer demand and savings remain [open questions](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/27).

### Recorded MiniGrid reward comparison

The [#705 study](minigrid-key-door.md#learning-from-sampled-rewards-after-four-demonstrations-705)
compared two copies of a GRU trained on four A demonstrations. One stayed
frozen and the other used game returns for REINFORCE updates. Each policy
solved 0/64 sampled B episodes and 0/64 sampled C_train episodes across
seeds 76–79. The original circadian networks use supervised error for their
optional reward scale. Circadian predictive coding was outside this study.

The [offline replay](reward-replay-candidate.md) checks all 788 episodes
from #705 using recorded actions. It reconstructs outcomes without running
the policy or training. The data includes development probes and failures.
Use it only for inspection. Training, model selection and final room D
evaluation are excluded.

Two later studies have separate records. With
[color exchange in #713](minigrid-key-door.md#does-exchanging-all-colors-during-demonstration-training-help-713),
both exchanged policies finished at 2/8 on A. With
[GRU context in #733](minigrid-key-door.md#can-the-network-use-the-cue-without-sacrificing-turn-timing-733),
both frozen and updating policies solved A and C_train together for all
four seeds on return to A. The swapped associations appeared in training.

## Intended Use

- Research and educational experimentation with biologically inspired learning dynamics.
- Controlled benchmarks against backpropagation and traditional predictive coding.

## Not Intended For

- Safety-critical production decisions.
- Unreviewed deployment in medical, legal, or financial decision pipelines.

## Model Family and Comparison Boundaries

| Route | Implemented behavior | Interpretation |
|---|---|---|
| Legacy NumPy binary networks | Ordinary PC relaxes every hidden layer against fixed priors. Circadian PC relaxes the final hidden layer and propagates its prior gradient through earlier layers. Both have a backpropagation MLP reference. | The neutral control matches ordinary PC locally with one hidden layer. The [deeper legacy rankings](evaluation-protocols.md#numpy-algorithm-and-comparison-scope) compare different updates and remain descriptive. |
| Opt-in coupled NumPy PC and CPC | Both relax all hidden states under one [binary energy](coupled-predictive-coding.md). The neutral CPC preset updates chemistry with every plasticity gate fixed at one. | [Matched fixtures](coupled-neutral-control.md) reproduce PC parameters, energies and predictions over four updates at one, two and four hidden layers. [Active CPC](coupled-attribution.md#outcome) had higher binary cross-entropy than neutral CPC in all 12 main pairs on one synthetic stream. |
| Torch `frozen_shared_representation` | One frozen ResNet-50 feature bank; backpropagation tanh MLP, PC and circadian heads start from identical parameter tensors and share cached batches. | This is a head comparison. Equal starting tensors and examples do not by themselves equalize relaxation work, guard scoring, elapsed time or later capacity. Separate fixed-width and resource protocols record their own controls. |
| Torch `unmatched_reference` | Image-level ResNet runner; backpropagation can train its backbone, while PC and circadian use manual head updates on a frozen backbone. | Different trainable representations and head architectures prevent direct mechanism attribution. |
| Torch `end_to_end_backprop` | Separate practical backpropagation reference with a trainable ResNet backbone. | Its image training costs and scores have a separate scope from cached-feature head training. |

NumPy models use binary sigmoid outputs and float64 arrays. Torch heads use
multiclass softmax outputs and initialize float32 tensors. The
[backend capability matrix](backend-capability-matrix.md) records additional
clock, structure, replay and snapshot boundaries. Matching feature names do not
establish numerical equivalence across backends.

### Circadian mechanisms

Wake training can accumulate and decay chemistry, gate local updates, apply
supervised-error scaling, and track importance. Sleep can reset chemistry,
rescale weights through homeostasis, split/prune neurons and, in NumPy, replay
retained labeled training examples. Trigger, budget, replay and structural
settings are configurable and must accompany a result.

`sleep_mode="legacy"` preserves the existing budget-gated behavior.
`sleep_mode="components"` enables independently switched components even when
split/prune budgets are zero. `sleep_mode="disabled"` makes sleep a no-op.
The Torch head has no sleep replay buffer or replay updates. An isolated split's
function-preservation check does not imply that a combined sleep event preserves
predictions: pruning, homeostasis, replay and guard rollback have separate effects.

## Training Data and Information Access

- NumPy studies use generated binary toy data, including two-phase distribution shifts.
- Vision routes use synthetic images or torchvision-backed CIFAR-10/CIFAR-100.
  Cached-feature studies use one resolved random or pretrained backbone;
  pretraining and weight provenance remain part of the experiment specification.
- Corrected guard-separated vision protocols distinguish wake training, a labeled
  inner guard, outer validation and final test. The guard can drive stopping or
  sleep rollback; outer validation selects settings in the declared tuning route.
  Final test is scored after the required training and selection gates, and does
  not set training, stopping or configuration-selection decisions.
- NumPy data access depends on the named protocol. Arrived-role studies construct
  phase B after the required phase-A work; global final-role gates cover their
  declared trial families. Earlier corrected profiles and offline dynamics plots
  have different information access and selection limits. In particular, plotting
  future-phase validation offline does not demonstrate strict-online learning.

Prediction uses feedforward states. Label-conditioned latent relaxation belongs
to training and is not used to compute held-out predictions. The
[evaluation protocols](evaluation-protocols.md) specify exact roles, label arrival,
selection timing, replay exposure and final-release gates for each route. Historical
test-informed outputs and reproduction protocols retain their original labels.

## Evaluation and Resource Accounting

Use the declared held-out metrics: accuracy and cross-entropy, and for continual
studies the specified retention, forgetting and adaptation endpoints. Preserve
the predeclared seeds, comparison directions, uncertainty family and failed or
undefined outcomes. A low training diagnostic alone does not establish better
held-out performance.

PC/circadian `energy` and vision `final_energy` are training diagnostics from
relaxed states. They differ from held-out feedforward cross-entropy; normalization
also depends on hidden width and, in Torch, class count. They are not a common
optimization loss across methods or backends. Exact formulas and local gradient
limits are in the [learning mathematics](learning-mathematics.md).

Resource comparisons must identify their scope: feature extraction/setup, wake
updates, latent steps, replay examples, guard evaluations, sleep attempts and
committed or rejected work. Record capacity trajectories and trainable parameter
counts as well as latency/throughput. Head-training time does not include every
image-pipeline cost. Process RSS and CUDA allocator measures have different
ownership and sampling scopes; a sampled RSS ceiling is a soft observed limit.
Checkpoint and observation costs must be included when the protocol measures them.
See [original outcomes against compute and memory](p610-outcome-cost-presentation.md).

## Recorded Results and Known Limitations

- No universal circadian advantage is established. The corrected seven-seed
  [hardest toy profile](p62-corrected-profile-results.md) has lower mean circadian
  balanced accuracy than PC. It remains a descriptive reproduction of a previously
  tuned profile, with unmatched deeper updates and unequal capacity/work.
- The retained [primary confirmation findings](p612-confirmation-findings.md)
  leave H1–H4 unresolved within their declared primary evidence. Intervals crossing
  zero do not establish equivalence. Derived reports and repeated identical inputs
  do not add independent replications or establish fresh seed/source/runtime provenance.
- Sleep, replay and structural policies can underperform. Inactive components,
  rejected events, null results and negative outcomes remain part of the evidence.
- Historical chart source/per-seed records, some original run records and complete
  historical dependency environments are missing. Current constraints and an earlier
  feasibility request cannot supply another run's original versions. Consult the
  [original publication register](published-experiment-register.md).
- Broader confirmation admission, deeper matched NumPy attribution and repository
  release gates remain scoped by the [development plan](../DEVELOPMENT_PLAN.md).
  The deferred guard repair has not been completed. Local correctness or metadata
  checks do not establish those unfinished scientific requirements.

## Checkpoints and Reproducibility

Full-state snapshots and trusted local continuation exist for supported toy,
continual and Torch routes. The fixed v14 NumPy route resumes complete unscored
trial prefixes, then repeats its global gate before final release. It does not
provide a mid-trial cursor or cross-version checkpoint compatibility. See
[checked v14 resume](v14-checked-resume.md) and
[atomic artifact publication](atomic-artifact-publication.md); atomic directory
visibility does not imply full filesystem crash durability.

[Dependency reproducibility](dependency-reproducibility.md) records the tested
Windows NumPy and CPU Torch environments, installation checks and their limits.
Current dependency constraints and historical saved-environment evidence are
separate records. Preserve protocol IDs, exact source/config/input identities,
environment facts, original artifacts and failed attempts when reproducing a result.

## Ethical Considerations

- No personal data is required by default benchmark workflows.
- Public benchmark claims should include dataset, seeds, and configuration details for reproducibility.

## Maintenance Status

Active research repository; APIs and defaults may evolve.
Use release tags for stable references in external projects, and retain the exact
commit plus local source identity used for any reported experiment. See the
[README](../README.md) for current commands and compatibility routes.
