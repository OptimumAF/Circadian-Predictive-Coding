# Read the four historical P6.7 process receipts

Start with the [training record](p67-confirmation-training-results.md#local-artifacts)
for the two sealed runs. Use the [scored record](p67-confirmation-scored-results.md#complete-local-artifacts-and-provenance)
to see when final access occurred. Each process had a distinct request and
audit. The results match within each stage. Keep all four costs separate.
Gating and replay share ten seeds, so 60 family/seed rows represent 50
distinct sources. A repeat adds no independent seeds.

## Export the receipts

For a separately authorized export from the checkout root, point `$runs` at
the physical directory containing these folders and their `-repeat` siblings.
Each holds a request, result and audit. Use an absent directory `$new`
under an existing parent outside the runs tree. Choose stable, disjoint
absolute local paths on Windows drive D:. Avoid links, junctions and `..`.

- `p67-confirmation-train`
- `p67-confirmation-scored`

```powershell
python -B -m scripts.export_p67_receipts --runs-dir "$runs" --output-dir "$new"
```

The exporter checks all twelve files twice against the historical
[publication register](published-experiment-register.md). Each pass
covers 274,042,179 bytes in chunks of at most 64 KiB. All twelve pins must
match before it decodes the eight requests and audits. It hashes each
result as bytes only. It checks each audit's request and result identities
and each scored request's references to **both** training bundles.

Check for exit zero and a complete `manifest.json` written last after the
second pass. The manifest fits in 16 KiB. Verify `schema` against
`p67-receipts-v1`, read `python` and compare `bytes` and `sha256` in `inputs`
and `outputs` to each named file. Check `receipts.json` (128 KiB maximum)
and `receipts.md` (16 KiB maximum). Ordinary refusals exit 2. Preserve
partial outputs and use a fresh destination for any later authorized export.

In `receipts.json`, match `schema_id` to the manifest schema. Use `stage`
and `attempt` to select one entry in `rows`. Match its `request_sha256`,
`result_sha256` and `audit_sha256` to that directory's manifest entries.
The separate scoring repetition validation record falls outside these
twelve files.

For example, compare `train` / `original` with `train` / `repeat`. Expect a
shared result digest and separate request and audit digests. Match the
work counters before comparing elapsed times. For a scored row, follow
the [historical reference check](p67-confirmation-scoring-readback.md) to
understand which training declarations the scoring parent used.

## Identify the release boundary

**Training** used the inner guard. Outer selection and independent final
release stayed off. **Scoring** kept outer selection off. Each scored
process first checked both training bundles, trained again and checked
the held states across all 560 cells before releasing final views.
The reference check itself had no release authority.

In each scored process, 120 releases supplied 120 input and 120 target reads.
The 1,680 prediction calls covered A after A, A after B and B after B,
with 67,200 example visits. In training rows, `final_observation: null` means
the final phase was outside that process. [B after A](matrix-reading.md)
remains unmeasured even in scoring. A zero initial A score explains
the [two undefined ratios](intervals-view.md). Both scored workers reported
zero numerical prediction errors.

The historical [observer](p67-confirmation-final-observation.md) follows
calls on the supplied inventory. It records `source_provenance_verified`
as false. Matching saved source declarations and file hashes cannot
establish actual isolation or authorize new role access. The exporter
checks saved source-map identities. It neither audits the current runtime
nor invokes the original scientific readers.

## Count the work once per process

Each worker recorded 15,210 executed updates under a 16,000-update cap.
Compare `observed_updates` with `work`. Keep 13,440 wake, 1,724 applied
replay and 46 rejected replay updates in the executed total.
The 770 guard attempts include 1,540 evaluations on 28,320 example visits.
The model clock can roll back while the optimizer counter keeps the charge.
The 46,080 array bytes count retained rows before copies. Compare those
with the [resource inventory](resources-reading.md) separately from RSS.

The child limit was 600 seconds. Worker time sits inside parent time. The
scored parent clock starts at request publication after the initial reference
check. Subtracting the training duration from the scored duration cannot
isolate evaluation time. The 512 MiB limit applied to observed absolute
worker RSS. Sampling every 5 ms and at boundaries included held copies,
validation and result serialization. It could miss
brief peaks. Output framing and parent publication fall outside that sample.
Per-arm runtime, peak memory and FLOPs remain unknown.

## Verified export

The January 1 check matched all twelve file identities twice. A separate
readback checked the eight small records, both training references per
scored process, all four public rows and all 24 displayed table entries.
Result bodies received byte checks only. The [verification record](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/1088)
identifies the checked revision and local output. The original workers
recorded the measurements below.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `receipts.json` | 4,931 | `4080e1e596a80cad4b99e055b692b7efe4872822415995defa7e878a1232ccaf` |
| `receipts.md` | 3,307 | `1865c2d926c7f256f37edfa3e52ea8a233d635d192bac879ee4700671fcea50d` |
| `manifest.json` | 2,311 | `8e3b86741ff41495d4301743f11c86156b44211bb7b960f03a98bef25931c815` |

## Verified process receipts

### Process costs

| Phase | Attempt | Child (s) | Parent (s) | Start RSS (bytes) | Peak RSS (bytes) | Samples | Interval (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | Original | 32.50460129999556 | 44.24597899999935 | 44978176 | 462479360 | 32315 | 0.005 |
| Training | Repeat | 32.650750799999514 | 44.65887279999879 | 44769280 | 462348288 | 32319 | 0.005 |
| Scoring | Original | 68.52210030000424 | 71.07376859999204 | 47513600 | 234356736 | 45855 | 0.005 |
| Scoring | Repeat | 68.2845621999877 | 70.66888240000117 | 47288320 | 234295296 | 45838 | 0.005 |

Parent and child clocks overlap. The sampled child peak can miss brief
spikes. Per-arm elapsed time and RSS remain unknown.

### Training work

| Phase | Attempt | Cells | Wake | Applied replay | Rejected replay | Executed updates |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Training | Original | 560 | 13440 | 1724 | 46 | 15210 |
| Training | Repeat | 560 | 13440 | 1724 | 46 | 15210 |
| Scoring | Original | 560 | 13440 | 1724 | 46 | 15210 |
| Scoring | Repeat | 560 | 13440 | 1724 | 46 | 15210 |

Scoring includes training. Executed updates include replay that the
guard later rejected. The optimizer observer counted those calls.

### Optimizer observations

| Phase | Attempt | Attempted | Executed | Backprop | PC | Circadian |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Training | Original | 15210 | 15210 | 3708 | 3948 | 7554 |
| Training | Repeat | 15210 | 15210 | 3708 | 3948 | 7554 |
| Scoring | Original | 15210 | 15210 | 3708 | 3948 | 7554 |
| Scoring | Repeat | 15210 | 15210 | 3708 | 3948 | 7554 |

### Guard and storage

| Phase | Attempt | Attempts | Evaluations | Examples | Retained arrays (bytes) | Peak width |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Training | Original | 770 | 1540 | 28320 | 46080 | 14 |
| Training | Repeat | 770 | 1540 | 28320 | 46080 | 14 |
| Scoring | Original | 770 | 1540 | 28320 | 46080 | 14 |
| Scoring | Repeat | 770 | 1540 | 28320 | 46080 | 14 |

Retained array bytes cover labeled rows before copying. Width includes
temporary growth. Repeats reuse the same seeds.

### Access and release

| Phase | Attempt | Outer selection scored | Final released |
| --- | --- | ---: | ---: |
| Training | Original | no | no |
| Training | Repeat | no | no |
| Scoring | Original | no | yes |
| Scoring | Repeat | no | yes |

Each scoring request binds both training receipts. Only scoring
recorded final observations. Count field reads separately from views.

### Final observations

| Phase | Attempt | Release attempts | Views released | Input attempts | Input reads | Target attempts | Target reads |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Scoring | Original | 120 | 120 | 120 | 120 | 120 | 120 |
| Scoring | Repeat | 120 | 120 | 120 | 120 | 120 | 120 |

### Predictions

| Phase | Attempt | Attempts | Returns | Examples | Numerical errors | Unexpected errors | Blocked calls | Source verified |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scoring | Original | 1680 | 1680 | 67200 | 0 | 0 | 0 | no |
| Scoring | Repeat | 1680 | 1680 | 67200 | 0 | 0 | 0 | no |

Source verified refers to the final-call observer. It recorded calls
against the supplied inventory. The separate file checks bind saved bytes.
