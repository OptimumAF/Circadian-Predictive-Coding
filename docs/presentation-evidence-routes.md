# Where to find historical research presentations

Start here to locate a saved comparison, check its limits, or find out which
original input is missing. Each family link opens the document that made the
claim. A linked guide describes what reviewers checked. For example, the
[Pareto trial tables](legacy-pareto-trial-report.md) preserve observations
without assigning seed IDs, and the [continual shift tables](legacy-continual-profile-report.md)
keep the two tuned profiles separate from later corrected repeats.

## How to read the inventory

The [publication register](published-experiment-register.md) identifies the
original claims. The [dated index](research-presentation-index.md) lists their
path counts and earlier acceptance decisions. The [coverage record](research-presentation-coverage.md)
adds later reviews. This companion keeps those reviews separate because the
original table can still say *Pending* for a family with a later saved view.
For example, the Pareto JSON and its conflicting Markdown summary each have a
row, even though one guide checks both.

The 62 family rows list **589 original path entries**. An entry may identify
a request, a report, an audit, or another copy of a saved result. The sum
does not count independent runs. The publication register separately describes
**708 saved records** and **724 total record rows**. Neither total can replace
the family path counts. Zero means the register names no original file.

The dated index lists 13 families with accepted scopes and 49 pending.
This guide splits those 49 according to the documentation available here.
The January 1, 2027 review here updates the 25 families earlier guides
described as **Review**. Ten P6.3 presentations checked both complete
bundles. The growth-control guide accounts for nine implementation records.
Two confirmation families now link all four process receipts to their inputs.
Ten views cover selected results or leave supporting paths to reconcile.
The two remaining reviews cover the fixed and current findings.
The original index stays dated.
The outcome and cost view has a separate P9.5a receipt.

| Label | Families | What to do before extending the presentation |
| --- | ---: | --- |
| Indexed | 13 | Reuse the narrow scope already named in the dated index. Bind any additional variant separately. |
| Later | 31 | Read the later saved checks even where the earlier index says pending. Verify the exact output is available before citing a figure. |
| Gap | 2 | Recover the missing original evidence. Keep the existing material historical while recovery is blocked. |
| Partial | 14 | Track which checks actually finished and preserve the outstanding or deferred steps. |
| Review | 2 | Begin with the original claim. Reconcile the exact saved inputs and existing outputs before proposing another view. |

A linked guide can document a local figure under `artifacts/runs/` that a clean
checkout lacks. **A guide alone does not establish that the figure is available.**
The links here lead to tracked documents. For the underlying limits use the
registered protocol and the guide together. Keep uncertainty in its recorded
form. An absent duration, memory reading or failure count remains unknown. A
saved copy adds no independent observation. This inventory grants no scientific
admission and reports no new reproduction.

## Historical benchmarks and illustrations

These historical vision studies used test data during tuning. Do not
compare them as matched, held-out evaluations. Missing costs, peak memory,
per-seed uncertainty and failure counts cannot be reconstructed from plots.
See [historical provenance](historical-benchmark-provenance.md) for the exact
scope of each mismatch.

| Family and original claim | Paths | Scope and guide | Limit or next check |
| --- | ---: | --- | --- |
| [legacy-multiseed-charts](../README.md) | 9 | Gap · [b15 chart readback](research-presentation-index.md) | Check the [three candidate filenames](legacy-cifar-source-gaps.md) together. Chart totals cannot supply paired uncertainty. The dashboard repeats the same evidence. |
| [legacy-cifar-full-48](../README.md) | 0 | Gap · [prose only](published-experiment-register.md) | Recover the [full run record](legacy-cifar-source-gaps.md), original path and environment first. Keep the 48-epoch claim separate from subset work. |
| [legacy-master-subset](../README.md) | 1 | Later · [b16 subset text](legacy-master-subset-figures.md) | Keep differences in trainable capacity and the throughput discrepancy. The seed ID is absent. |
| [legacy-pareto](historical-benchmark-provenance.md) | 1 | Later · [b17 discrepancy check](legacy-pareto-figures.md), [trial tables](legacy-pareto-trial-report.md) | Retain saved means, standard deviations and ordered positions. Individual seed associations and memory use remain unknown. |
| [legacy-policy-sweep](historical-benchmark-provenance.md) | 1 | Later · [b18 policy tables](legacy-policy-sweep-figures.md), [trial positions and costs](policy-trial-table.md) | Keep the empty setup and lower-scoring cases. No per-seed uncertainty or baseline comparator is available. |
| [legacy-tuning-hardest](historical-benchmark-provenance.md) | 1 | Later · [b19 claim audit](legacy-hardest-tuning-figures.md) | Keep both disputed speed claims, their counterexamples and unmatched capacities. Loss and energy have different meanings. |
| [legacy-pareto-summary](historical-benchmark-provenance.md) | 1 | Later · [b17 mismatched summary](legacy-pareto-figures.md) | Isolate the 14-epoch claims. Recover their actual source before claiming a relationship to the 20-epoch records. |
| [legacy-continual-strength](historical-benchmark-provenance.md) | 1 | Later · [b20 tuned text](legacy-continual-strength-figures.md), [two-profile report](legacy-continual-profile-report.md) | Keep the undefined spread and missing per-seed costs. Avoid interpreting rounded differences as significance. |
| [legacy-continual-hardest](historical-benchmark-provenance.md) | 1 | Later · [b21 tuned text](legacy-continual-hardest-figures.md), [two-profile report](legacy-continual-profile-report.md) | Preserve fractional sleep fields and the mixed retention outcome. Keep this setup separate from the animation. |
| [illustrative-circadian](../README.md) | 1 | Later · [b23 illustration](circadian-illustration-validation.md) | Keep the GIF labelled illustrative. No experimental telemetry is available. |
| [legacy-hardest-animation](../README.md) | 2 | Later · [b22 animation](legacy-hardest-animation-validation.md) | Preserve the earlier test-informed settings and missing invocation. Do not attribute these frames to the tuned text. |

### How the 12 README and documentation assets relate

These names come from the legacy asset table in the coverage record. They are
already included in the family counts above. The eight CIFAR views use the
same underlying aggregates. Changing the delivery format cannot recover a
missing seed or a confidence interval. The animation and illustration have
different origins from the charts.

| Family | Role | Asset paths relative to this guide |
| --- | --- | --- |
| legacy-multiseed-charts | Static benchmark views | `figures/benchmark_accuracy.png`, `figures/benchmark_inference_latency_p95.png`, `figures/benchmark_overview_compact.png`, `figures/benchmark_train_speed.png` |
| legacy-multiseed-charts | Interactive counterparts | `figures/interactive_benchmark_accuracy.html`, `figures/interactive_benchmark_inference_latency_p95.html`, `figures/interactive_benchmark_overview.html`, `figures/interactive_benchmark_train_speed.html` |
| legacy-multiseed-charts | Navigation page | `index.html` |
| legacy-hardest-animation | Earlier profile | `figures/hardest_mode_dynamics.gif`, `figures/interactive_hardest_mode_dynamics.html` |
| illustrative-circadian | Illustration | `figures/circadian_sleep_dynamics.gif` |

## Continual learning and repeat checks

Read the source role and release protocol for each family. Synthetic controls
and repeated copies cannot establish physical execution, independence or
production performance. Count shared work only once. Keep sleep, replay,
training and serving work separate, including work later rolled back.

| Family and original claim | Paths | Scope and guide | Limit or next check |
| --- | ---: | --- | --- |
| [arrived-v1](evaluation-protocols.md) | 2 | Later · [b24 confirmation fixture](arrived-confirmation-figures.md) | Keep candidate ties and both unfavorable Circadian comparisons against predictive coding. The two-seed spread is descriptive. |
| [replay-v8](replay-retention-audit.md) | 1 | Later · [b25 synthetic fixture](replay-v8-smoke-figures.md) | Separate policy RNG from model seeds. Retain ratios above one and lower Circadian scores. |
| [replay-v9-resume](replay-retention-audit.md) | 3 | Later · [b26 continuation](replay-v9-continuation-figures.md) | Preserve the protocol-name discrepancy. Matching saved outputs do not prove physical checkpoint equivalence. |
| [matched-replay-v9](replay-retention-audit.md) | 9 | Later · [b27 schedules](matched-replay-schedule-figures.md), [training](matched-replay-training-figures.md), [outcomes](matched-replay-outcome-figures.md) | Join the same schedule to its training and outcome records. Retain the lower Circadian aggregate under both policies and the exceptions by seed. |
| [side-effects-v10](replay-side-effect-audit.md) | 2 | Later · [b28 side effects](replay-side-effect-figures.md) | Preserve unchanged scores alongside altered diagnostics and equal recorded work. |
| [difficulty-v11](difficulty-modulation-comparison.md) | 2 | Later · [b29 modulation](difficulty-modulation-figures.md) | Preserve all zero score differences, negative forgetting and label-flip failures across both backends. |
| [structure-v12](structural-ranking-comparison.md) | 4 | Later · [b30 structural ranking](structural-ranking-figures.md) | Match training and result copies before counting cells. Keep zero and negative outcomes, including lower accuracy under importance ranking. |
| [trigger-v13](sleep-trigger-comparison.md) | 4 | Later · [b31 sleep triggers](sleep-trigger-figures.md) | Keep declared windows, reset costs and boundary hashes. Saved agreement cannot prove physical invocation. |
| [full-stack-v14](full-stack-trigger-comparison.md) | 8 | Later · [b32 family reconciliation](full-stack-family-reconciliation.md) | Preserve applied versus offered work, unfavorable periodic results and scaling counterexamples. Per-arm time and RSS remain unknown. |
| [fixed-v14-repeat](reproducibility-scope.md) | 6 | Indexed · [b3 fixed repeats](fixed-v14-repeat-figures.md) | Keep the shared environment and both original seeds visible. Repeat copies add no independent seeds. |
| [v14-schema-and-sidecars](versioned-run-manifest.md) | 110 | Partial · [b33 streams](v14-stream-validation.md), [measurements](v14-measurement-figures.md), [report checks](v14-report-figures.md) | Keep the schema checks distinct from model evidence. See the deferred presentation list below. |
| [phase6-smoke](phase6-smoke-matrix.md) | 38 | Partial · [b34 available evidence](phase6-available-evidence-reconciliation.md) | Keep 28 saved semantic records separate from ten structural-only records. Physical and presentation criteria remain open. |
| [corrected-profile-repeats](p62-corrected-profile-results.md) | 24 | Partial · [b35 pair closure](corrected-profile-repeat-pair-closure.md), [contrast layout](corrected-profile-score-contrast-projection.md) | Preserve the tuned policy, timing exclusions and incomplete page validation. A layout cannot qualify the remaining pages. |

### Deferred presentation checks

The [Phase 6 inventory](phase6-smoke-evidence-inventory.md) records the human
deferral of v14 b33b2, c2b and d2b. For d2b, reviewers saw 32 of 47 pages.
The [available-evidence reconciliation](phase6-available-evidence-reconciliation.md)
keeps b34b2a deferred. Corrected-profile [source and layout](corrected-profile-score-contrast-projection.md)
covered b35c11a. The [development log](development-log.md) records that
b35c11b required 118 contrast pages. The full set still lacks acceptance.
Preserve the earlier stops and deferred ownership repair. Wait for the
required human handoff before resuming those steps.

## Development studies and confirmation

For the first ten P6.3 families, all [60 file identities](p63-saved-identities.md)
matched. [All 20 audits](p63-audit-links.md) (#1025) named their own requests
and results. [Sleep development](p63-sleep-development-view.md) (#1026) covers 27 cells
and nine pairs. The [six-pilot ledger](development-ledger-view.md) (#1027) covers
168 outer-selection cells and 174 pairs. The [training tables](factor-work-view.md)
(#1030) cover 108 schedule, combined and parent preflight cells. Those workers
kept outer selection, confirmation and final roles sealed. The separate
[scored tables](factor-scores.md) (#1082) connect those 108 cells to
153 ordered differences and 51 published descriptive summaries.

Before extending a view, check the original request, manifest, versions,
seeds, controls, caps, failed attempts and negative findings. Keep implementation
checks, confirmation training and scored confirmation separate.
Current tooling and smoke environments cannot supply missing original versions.

| Family and original claim | Paths | Scope and guide | Limit or next check |
| --- | ---: | --- | --- |
| [p63-gating-pilot](p63-gating-pilot-results.md) | 6 | Later · [gating rows](pilot-pairs.md) | Compare the [weaker A start](p63-gating-pilot-companion.md) against the final ties. Minimum plasticity is unknown for ordinary PC. |
| [p63-replay-factor-pilot](p63-replay-factor-pilot-results.md) | 6 | Later · [replay rows](pilot-pairs.md) | Preserve the [early preview](p63-replay-pilot-companion.md), twelve extra updates per enabled arm and backprop loss on seed 59. |
| [p63-sleep-factor-preflight](p63-sleep-factor-preflight-results.md) | 6 | Later · [sleep preflight](p63-sleep-preflight-view.md) | Read 15 tied guard attempts separately from the 12 no-event controls. The forced rollback was a fixture. |
| [p63-sleep-factor-development](p63-sleep-factor-development-results.md) | 6 | Later · [sleep development](p63-sleep-development-view.md) | Compare all 27 scores and nine differences. Keep the lost B example on seed 71 and the undefined and above-one retention ratios. |
| [p63-schedule-factor-preflight](p63-schedule-factor-preflight-results.md) | 6 | Later · [schedule preflight](factor-work-view.md) | Trace 18 accepted periodic attempts across 216 decisions. Adaptive inactivity differs from forced refusal in tests. |
| [p63-schedule-factor-development](p63-schedule-factor-development-results.md) | 6 | Later · [schedule development](factor-scores.md) | Adaptive sleep stayed inactive. Compare all 27 differences with the extra replay work under periodic sleep. |
| [p63-combined-factor-preflight](p63-combined-factor-preflight-results.md) | 6 | Later · [combined preflight](factor-work-view.md) | Trace 18 task-B rollbacks and 26 paid rejected updates across 648 decisions. Separate own guards from shared commits. |
| [p63-combined-factor-development](p63-combined-factor-development-results.md) | 6 | Later · [combined development](factor-scores.md) | Keep the loss, gain and tie against replay-matched PC alongside 26 paid rejected updates per worker. |
| [p63-parent-factor-preflight](p63-parent-factor-preflight-results.md) | 6 | Later · [parent preflight](factor-work-view.md) | Separate the nine guarded zero-add events from applied splits across 24 cells and 216 decisions. |
| [p63-parent-factor-development](p63-parent-factor-development-results.md) | 6 | Later · [parent development](factor-scores.md) | Use both guide lines per row for all five metrics. Check the 60 differences alongside guard work and changing widths. |
| [p63-parent-acceptance](p63-parent-control-acceptance.md) | 9 | Later · [implementation records](growth-acceptance-records.md) | Distinguish the two operations and final log append. These nine files add no observations. |
| [p67-confirmation-train](p67-confirmation-training-results.md) | 6 | Later · [training receipts](p67-receipts.md) | Both training triples kept final access sealed. Compare the [resource scope](resources-reading.md). The [work index](cost-index.md) cannot prove isolation or release. |
| [p67-confirmation-scored](p67-confirmation-scored-results.md) | 6 | Later · [scoring receipts](p67-receipts.md) | Each worker referenced both training bundles and recorded 120 releases. See the [matrix](matrix-view.md). Keep the two undefined ratios and the independent repetition receipt separate. |

## Reports derived from earlier publications

A derived row cannot count again as a trial. Trace each transformation to its
named upstream version. Keep uncertainty at the same level of aggregation and
retain unmeasured cases and the full comparison set. A parent report can have
a different provenance and failure history from its inputs.

For the eleven **Partial** families, start with the [190 registered paths](derived-reports.md).
Each family has two primary files. Nine [result pairs](derived-report-pairs.md)
feed their views directly. The outcome figures and compact cost index use
different inputs. The two **Review** families below fall outside this count.

- **22 primary files** identify the paired reports. Read a repeat as a
  consistency check. It adds no independent observations.
- **16 requests and audits** link the [eight publications](report-receipts.md)
  for the matrix, resources, retention and confirmation reports.
- **Six further outcome files** connect the earlier JSON pair and four
  later request and audit records to the [two table versions](outcome-lines.md).
  The extra Markdown copies sit outside the register.
- **33 support files** cover the [six P6.12 operations](p612-receipts.md),
  their shared review records, and preserved failures. The first development
  freeze remains catalogued separately from the accepted revision.
- **108 [support records](report-support.md)** trace validation, corrections
  and handoff by exact digest across eight families. Thirteen have no match.
  A shared digest can name multiple paths and cannot establish execution.
- **Five timeout paths** remain outside that lookup as sources. Keep the
  interrupted result separate from the accepted pair.

The [exception table](derived-report-exceptions.md) identifies 22 failed
paths and five timeout paths within these counts, including preserved copies.
Keep them in the inventory and out of successful trial counts.

| Family and original claim | Paths | Scope and guide | Limit or next check |
| --- | ---: | --- | --- |
| [derived-matrix](p69-confirmation-matrix.md) | 11 | Partial · [comparison matrix](matrix-view.md) | Follow the corrected command through both audits and the handoff. Preserve [560 unmeasured slots](matrix-reading.md) and both undefined ratios. |
| [derived-resources](p610-resource-inventory.md) | 11 | Partial · [resource records](resources-view.md) | Compare the checkout reconciliation with [60 shared contexts](resources-reading.md). Preserve 1,980 unmeasured fields and four process-level peaks. |
| [derived-retention-costs](p610-retention-costs.md) | 11 | Partial · [retention](retention-view.md) | Trace both command versions through the handoff. Keep [storage states](retention-reading.md) separate and retain 300 gaps. |
| [derived-outcome-costs](p610-outcome-cost-presentation.md) | 28 | Partial · [P9.5a saved aggregate](historical-outcome-figures.md) | Trace [560 outcomes](outcome-lines.md) to both tables in each version. Of 20 other paths, five concern the timeout. Preserve both null reasons and the stored uncertainty. |
| [derived-cost-join](p611-confirmation-cost-join.md) | 5 | Partial · [joined costs](cost-index.md) | The compact input sits outside these five paths. Both inspections match [60 shared contexts and 180 child values](context-addresses.md). Read source 51, validation 52 and handoff 50 separately. |
| [derived-confirmation-report](p611-confirmation-report.md) | 10 | Partial · [confirmation report](intervals-view.md) | Trace [580 paired rows](paired-costs.md) to 470 of [560 cost rows](cost-index.md). Preserve the [11 unavailable bounds](intervals-reading.md). Separate shared work from the four support records. |
| [derived-confirmation-findings](p612-confirmation-findings.md) | 11 | Partial · [confirmation findings](hypothesis-crosswalk.md) | Find [116 primary classifications and the complete appendix](primary-lines.md). Keep all four decisions unresolved. |
| [derived-development-findings](p612-development-findings.md) | 15 | Partial · [development findings](development-ledger-view.md) | Follow [168 development cells](development-roles.md) to six settings and both saved role declarations. Preserve the failed fixture and seven typing errors. |
| [derived-confirmation-activity](p612-confirmation-activity.md) | 13 | Partial · [activity](activity-view.md) | Trace [proposals and selector calls](activity-proposals.md) across 3,650 decisions. Keep 60 replay offers separate. Retain both failed preflights and unknown commits. |
| [derived-fixed-findings](p612-complete-findings.md) | 5 | Review · fixed findings | Use “Match the report bytes” in the [identity guide](findings-publication-links.md). The [locator](findings-locator.md) refused hard-linked files. Both fixed outputs and three receipts still need verification. |
| [derived-current-findings](p612-current-findings-publication.md) | 33 | Review · current findings | Use “Follow the acceptance decisions” in the [publication guide](findings-publication-links.md). Separate the first observer failure from the four accepted operations. The later [locator refusal](findings-locator.md) concerns file layout. |
| [derived-pilot-variability](p67-pilot-variability.md) | 41 | Partial · [pilot variability](precision-view.md) | Trace three observations per vector through [the original budget](precision-reading.md). Both reports were checked. Of the 39 supporting paths, 13 document [failures and preserved copies](derived-report-exceptions.md). |
| [derived-precision-feasibility](p67-precision-feasibility.md) | 34 | Partial · [precision feasibility](precision-reading.md) | The 32 supporting records include five failure paths. See [both reports](precision-view.md). All 90 conditional forecasts missed and 26 remain unresolved. No precision guarantee. |

## Vision studies and resource controls

The vision families already had narrow scopes in the index. These links separate
a feasibility request from a selection decision, a smoke fixture and an actual
reported comparison. Even a matching dependency name cannot establish that two
of those used the same environment. Preserve device, wall-time and memory scopes.

| Family and original claim | Paths | Scope and guide | Limit or next check |
| --- | ---: | --- | --- |
| [vision-synthetic](../README.md) | 3 | Indexed · [b11 synthetic smoke](vision-synthetic-smoke-figures.md) | Retain the declared selection and confirmation roles. A synthetic check gives no real-image ranking. |
| [vision-random-cifar](../README.md) | 7 | Indexed · [b12 random features](vision-random-cifar-smoke-figures.md) | Keep development, request and outcome evidence together. Do not combine the random and pretrained settings. |
| [vision-pretrained-cpu](../README.md) | 4 | Indexed · [b13 pretrained CPU](vision-pretrained-cifar-smoke-figures.md) | Keep the original CPU method order and all recorded attempts. This smoke does not qualify a CUDA budget. |
| [vision-pretrained-cuda](../README.md) | 5 | Indexed · [b14 pretrained CUDA](vision-pretrained-cuda-smoke-figures.md) | Retain the deferral and retry alongside the recorded result. Do not transfer its runtime to the CPU case. |
| [vision-feature-profile](../README.md) | 2 | Indexed · [b8 development features](vision-feature-profile-figures.md) | Keep feature extraction bytes and elapsed scope separate from final-test performance. |
| [vision-feasibility](../README.md) | 2 | Indexed · [b9 feasibility](vision-feasibility-figures.md) | Preserve the projected resource boundary. Do not transfer request versions to later confirmation. |
| [vision-selection](../README.md) | 4 | Indexed · [b10 candidate selection](vision-selection-figures.md) | Retain all attempted candidates and failures. Keep selection within its development role. |
| [vision-confirmation](../README.md) | 10 | Indexed · [b1 and b2 matched confirmation](research-presentation-coverage.md) | Retain the lower Circadian accuracy in both comparisons, the descriptive three-seed spread, sampled process RSS and separate CUDA measures. |
| [vision-order-control](../README.md) | 4 | Indexed · [b4 reversed order](vision-order-control-figures.md) | Preserve zero test accuracy for each method and the nine zero score differences. Two orders of one seed add no replication. |
| [vision-environment-smoke](../README.md) | 4 | Indexed · [b7 environment check](vision-environment-smoke-figures.md) | Keep the initial failure with its retry. Do not transfer environment evidence to another run. |
| [vision-loader-control](../README.md) | 2 | Indexed · [b5 loader control](vision-loader-control-figures.md) | Retain same-worker repeats and worker counts. Keep loader work distinct from training and process isolation. |
| [vision-memory-control](../README.md) | 1 | Indexed · [b6 memory control](vision-memory-control-figures.md) | Keep sampled CPU RSS distinct from the nine missing CUDA fields. Continuous peak memory is unknown. |

## Next evidence check

Keep the chart and full-data gaps open until the original records surface.
The [policy trial table](policy-trial-table.md) connects the two saved
top-ten lists to the cost and accuracy of all 18 trials, including the empty
configuration. The original local image pairs remain missing. The table
does not recover the tie rule, seeds, uncertainty, peak memory or a matched
baseline. Keep the test-informed search separate from confirmation.

For a fast documentation-only readback of the family IDs, counts, claim targets
and guide paths, run the following from the repository root.

~~~powershell
python -B -m pytest -q -p no:cacheprovider tests/test_presentation_evidence_routes.py
~~~

This check reads the three Markdown inventories and this guide. It checks local
filenames without opening any measurement. [P9.5b](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/33)
still requires review of evidence, publication assets and unfinished presentations.
