# Why do the same P6.12 findings have two acceptance records?

**P6.12b2 accepted the synthesis. P6.12b3 later established publication and
independent readback.** The [fixed guide](p612-complete-findings.md#acceptance-evidence)
ends at the first decision. Its pending flags describe what remained at that
point. The [later audit](p612-current-findings-publication.md#complete-acceptance-evidence)
accepted b3, b and P6.12. Broader confirmation and matrix gates remain open.

## Match the report bytes

Compare the recorded byte counts and SHA-256 values in
[b2 lines 74–77](p612-complete-findings.md#acceptance-evidence) and
[b3 lines 100–103](p612-current-findings-publication.md#complete-acceptance-evidence).
Each row below identifies the same output in both guides.

| Output | Bytes | SHA-256 |
| --- | ---: | --- |
| JSON | 322,781,259 | `a090ecf6c16bd20c46af71b6bb625aec7f5cabd5b53fdb114bcb482f6468e743` |
| Markdown | 1,305,992 | `5110e724a82452d7d7d53bb8ffd4f4ee654f9bc6e38be6b6a54812d2248dd8af` |

The [development log](development-log.md) records `findings.result.json` and
`findings.md` in both sets of directories. Look for
`p612-complete-findings-v3{,-repeat}-pure` at lines 55548–55559 and
`p612-complete-findings-current-v2{,-repeat}` at lines 55745–55778.
The version labels refer to separate stages.

The [publication register](published-experiment-register.md#named-publications-and-evidence-families)
lists five paths for `derived-fixed-findings` and 33 for `derived-current-findings`
at lines 66–67. Both remain in [Review](presentation-evidence-routes.md#reports-derived-from-earlier-publications).
The path counts include publication records. Matching report bytes add no
seeds. Each stage retains its own source bindings, validation receipt and audit.

## Follow the acceptance decisions

1. The [P6.10b timeout](p610-outcome-cost-presentation.md#repaired-revision-same-gates-and-budgets-preserved-timeout)
   left five partial files and an outstanding claim. The killed child's
   terminal reader and guard counts remain unknown. Its partial audit could
   not establish publication.
2. The [first synthesis](p612-complete-findings.md) failed before acceptance.
   The fixture expected `elapsed_seconds` where the partial audit recorded
   `derivative_validation_elapsed_seconds`. The corrected checks preserved
   that failure. Two complete derivations then reproduced the files above
   from fixed inputs. The original b2 audit accepted only that step.
3. The [first publication observer](p612-current-findings-publication.md#preserved-observer-failure)
   missed nested development and preflight checks after publication had
   completed. Matching bytes alone could not qualify that attempt. Its
   terminal guard counts remain unobserved. The failed observation consumed
   566.761 parent seconds of the original 3,360-second budget.
4. The corrected observer distinguished nested calls from direct checks.
   Each accepted operation recorded 108 development bundle returns and
   72 canonical preflight returns across the three ports. The four operations and
   failed observation used 2,849.109 seconds under the same cap.
   Two exclusive publications and two fresh independent readbacks passed.
   The [separate publication audit](p612-current-findings-publication.md#complete-acceptance-evidence)
   records the later decision. The original JSON still describes its earlier
   validation boundary. This comparison uses the recorded identities only.

## Trace a claim through the saved views

Start with the [six pilots](development-ledger-view.md). Keep those 168
development cells separate from the 560 [confirmation cells](matrix-view.md).
Match family and seed before comparing the same endpoint across arms.
Follow the ordered pair in the [interval guide](intervals-view.md) and then the
[hypothesis crosswalk](hypothesis-crosswalk.md). All 105 eligible simultaneous
intervals include zero. Eleven statements lack an eligible interval.
H1–H4 remain unresolved in the measured settings. Equivalence remains unproved.

For a work claim, find the decision owner in the [activity table](activity-view.md).
The 3,650 decisions and 60 replay offers use different units. One shared
decision can affect several arms. Check rollback work against the
[resource inventory](resources-view.md). Its four process observations
cannot supply per-arm elapsed time or peak resident memory.
