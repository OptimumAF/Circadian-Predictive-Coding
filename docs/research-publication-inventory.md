# Find a historical publication and its saved inputs

Use the [presentation routes](presentation-evidence-routes.md) to pick a family.
Use this inventory to find each original path, its registered size and SHA-256,
the named claim, and where reviewers can check a citation. The current
[experiment register](published-experiment-register.md) and [dated coverage
record](research-presentation-coverage.md) explain the original limits.

From the repository root in a local Git checkout, run any one command.

```text
python -B scripts/research_publication_inventory.py
python -B scripts/research_publication_inventory.py --family derived-cost-join
python -B scripts/research_publication_inventory.py --all
```

The default JSON lists every family and the repository totals. `--family`
selects a family and its members while keeping global totals. `--all` also
lists unassigned records and README asset links. Output goes to stdout.
The reader uses a single committed HEAD, the dated publication register,
tracked claim and route Markdown, and Git tree names. Local edits appear
after commit. File names under study directories remain labels throughout.
No study body or linked image, HTML, release or website is fetched or rendered.

## Read the counts

The 62 families account for 589 distinct registered paths. The other 135
records keep their original reviewed roles in `unassigned`. The two directions
of membership must agree exactly. Matching a prefix alone would attach nine
pretrained controls to the broader random-feature CIFAR family.

The 589 entries have 439 distinct saved byte-count and SHA-256 pairs. Equal
identities keep their separate roles. A repeated copy supplies no new seed.
For example, the cost-join family has five paths and one file carrying saved
dependency assertions. The two full cost records share an identity. The
standalone projection and the compact report input have different scopes.
A saved assertion can come from a nested input. An absent version stays
unknown. Historical source lines refer to `original_revision`. Check
`same_document` before navigating by line in the current claim.

Each family retains its original limits, named missing inputs and unresolved
descriptions. The [routes](presentation-evidence-routes.md) supply the current
stage and next evidence check. A family with zero paths can document a gap.
The historical 48-epoch claim has no assigned run file.
The chart family names a missing summary CSV and a missing JSON. Its dashboard
repeats the same aggregate. Keep all human-deferred views and underlying
scientific restrictions in force.

## Interpret a mention

The inventory searches the family's claim document first. It then follows
the guide links in the scope and action columns from left to right. A guide
linked twice, even at different headings, appears once in `guides`. The
search covers the whole page. It stops if a linked guide is missing from
the commit.

For example, find the sleep preflight in the
[development routes](presentation-evidence-routes.md#development-studies-and-confirmation).
Its scope column links to the [guarded attempts](p63-sleep-preflight-view.md).
The inventory searches that guide and takes **Later** from the same column.
The action column separates 15 tied guard attempts from 12 controls with
no sleep event.

The categories below describe literal text in the selected commit.

| Field | Criterion |
| --- | --- |
| `same_line` | One physical line contains the entire registered path, decimal byte count and full digest. |
| `digest_only` | At least one complete digest token occurs, with no qualifying line. It may belong to another copy. |
| `unseen` | No complete digest token occurs in the inspected pages. A different ledger or an abbreviated citation may exist. |

Both positive labels require checking the cited context. Digest matching
alone cannot verify arms, variants, uncertainty, failures, shared work or
memory. A negative mention cannot establish missing study data. For example,
the [historical cost handoff](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/01d2f68a/docs/development-log.md#L53042) sits outside the
cost guide's search scope. Stored citations leave the original scientific
admission and presentation decisions open.

## Which checkpoint costs reached the historical figures?

Use the [retention guide](p610-retention-costs.md) to check storage at the
initial checkpoint and after tasks A and B. To look up each saved path, run
`python -B scripts/research_publication_inventory.py --family derived-retention-costs`.

The **11 registered paths have 10 distinct byte identities**. The original
guide gives a single digest for both matching results. Each publication has
its own request and audit. Only the source and two requests contain saved
dependency assertions.

The route search reports `digest_only` for ten paths and `unseen` for
correctness V1. Its full digest survives in the
[preserved command log](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/a127e557/docs/development-log.md#L54202-L54213).
The V1 writer sorted seven production paths. V2 recorded the observed order
of all thirteen format targets. The correction required no test rerun and
changed no outcome. Validation used V2.

This companion table sits outside the search. The
[retention entry](presentation-evidence-routes.md#reports-derived-from-earlier-publications)
remains **Partial**. The paths below identify saved files by their registered
metadata.

| Role | Registered path | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| Source | `artifacts/runs/p610-retention-costs-source.json` | 45,041 | `ef9a334f611e4dc7a52891834e4f08c6b035d6490d84afe1644a6cb29487d618` |
| Correctness V1 | `artifacts/runs/p610-retention-costs-correctness-validation.json` | 11,220 | `9ba6899b6ffc6d4e972c97d9d118a90f1d0c523dd80b6dfda7798677fa8f3379` |
| Correctness V2 | `artifacts/runs/p610-retention-costs-correctness-validation-v2.json` | 11,966 | `360433895ea5d573b5c81ff40821e07c2cf1280007235232724be3db3827df72` |
| Canonical request | `artifacts/runs/p610-retention-costs/retention-costs.request.json` | 22,157 | `5ca9de87ab8a00b8c32ba863059799c6ffed0d3fb3dbce06833b936ab07bcc3d` |
| Canonical result | `artifacts/runs/p610-retention-costs/retention-costs.result.json` | 17,804,510 | `3338c308a36425a82716e831bd276c46f6d2a2936d27afaec4930c239d04b970` |
| Canonical audit | `artifacts/runs/p610-retention-costs/retention-costs.audit.json` | 8,883 | `51834db87979d991f52b94e992eaf0a533c1406a51bb363e247dffce4f1df85d` |
| Repeat request | `artifacts/runs/p610-retention-costs-repeat/retention-costs.request.json` | 22,164 | `f2bc83044fa6160071f44917f386a7e1990843010e92c4143f67331fc18bdbf2` |
| Repeat result | `artifacts/runs/p610-retention-costs-repeat/retention-costs.result.json` | 17,804,510 | `3338c308a36425a82716e831bd276c46f6d2a2936d27afaec4930c239d04b970` |
| Repeat audit | `artifacts/runs/p610-retention-costs-repeat/retention-costs.audit.json` | 8,882 | `61e0c548ed4d730422681757ff5190e0ac2b285c3261e7d655aad2fa92507d40` |
| Validation | `artifacts/runs/p610-retention-costs-validation.json` | 23,476 | `c40d6086e874dd00125d4ec79d968275af3786112b16063618efc16e189f6b99` |
| Handoff | `artifacts/runs/p610-retention-costs-handoff-validation.json` | 71,965 | `27c172131fd960deeddc1d6cd179cf4b46d3b3dd81759846865237133bcbafb3` |

The [checkpoint inspection](p610-retention-costs.md#stored-inspection-and-semantics)
and [original acceptance audit](p610-original-acceptance-audit.md) have
separate register rows without a family assignment. The guide also records
a 329,301-byte Markdown companion for each result. Keep those roles outside
the eleven. The [later findings catalog](../src/config/p612_findings_inputs.json)
retains the handoff size and digest.

The [outcome and cost publication](p610-outcome-cost-presentation.md#complete-input-and-presentation-scope)
uses the canonical 17,804,510-byte ledger alongside the original report
and resource inventory. The [historical figure exporter](historical-outcome-figures.md)
pins the resulting 39,777,631-byte pure report before provenance was added.
P9.5a covers that aggregate view. A repeat adds no independent seed.

### Which memory numbers can I compare?

The [checkpoint accounting](adr/ADR-0166-recover-owned-retention-from-complete-checkpoints.md)
covers 560 cells at three stages. It resolves 300 fields missing from the
raw projection while retaining the original nulls and flags. At each of
the two later stages, 200 owners held eight rows at 24 bytes per row.
The 38,400 owned bytes plus 7,680 shared FIFO bytes across 60 contexts give
**46,080 array bytes before copies** at that stage. Count the shared arrays
once per context. Adding stages would double-count snapshots. The initial
shared zero comes from the protocol. Process RSS includes other allocations.

Recorded work includes 46 rejected replay executions among 15,210 optimizer
updates. Per-arm wall time, RSS and guard duration remain unmeasured.
The [report](p610-outcome-cost-presentation.md) retains 241 negative cell
metrics, two null cell metrics and 239 retention values above one. The
[historical intervals](historical-outcome-figures.md) retain the original
assumptions. All 105 eligible simultaneous intervals include zero. Eleven
statements lacked eligible intervals. The [findings](p612-complete-findings.md)
leave H1–H4 unresolved within the fixed settings.
The original ledger supports the historical presentation. P9.5b still needs a
separate check of any uncovered view and its measurements before rendering.

## Read the asset roles

The twelve legacy assets are already members of three families. Compare
the `legacy_asset` role with its tracked name and README target. Nine have
direct README references at the inspected revision. The remaining three
static benchmark PNGs are listed in the guide. The illustration retains
its nonexperimental role.

The README scan covers inline media and page links with the extensions listed
in the script. Relative paths and this project's GitHub Pages figure paths
are mapped to tracked names. Other external links, including badges, have
no local check. At `646073f8`, six later inspector links led to run pages
outside the legacy set with no tracked target. The README now directs readers
to the [local inspector instructions](key-door-inspector.md) and a tracked
cost report. The inventory reports the links at the selected commit.
Local copies, hosted availability, scientific validity and browser acceptance
remain separate checks.
The [parent inventory](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/33)
still requires original protocol, uncertainty, costs, losses, exclusions and
separately authorized review of any missing presentation.
