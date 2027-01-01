# Find a row in the historical P6.12 findings

After a successful export, use `index.md` to choose a table or find a family and seed. Then use
`rows.csv` to locate one of **4,732 data rows** in any of the four accepted
`findings.md` copies. Only addresses and digests appear in the CSV.

## Local verification stopped

The [January 1 archive check](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/1086)
refused the local layout. Both `findings.result.json` and `findings.md` had
three hard links in each of the two fixed directories and the first
accepted publication directory. The expected lengths matched. Lengths
alone cannot establish identity. No verified row index was published.

Keep the original files and refusal intact. A later check requires an
independently preserved archive that meets the physical requirements below
and a separately authorized run. The 48 synthetic cases exercise the tool
without establishing that the archived Markdown passes it.

## Which copy am I reading?

The [publication register](published-experiment-register.md#named-publications-and-evidence-families)
assigns five paths to the fixed synthesis and 33 to the later publication.
The two fixed results have separate operation records and a validation
receipt. The later family includes publication and readback records, the
first failed observation and the corrected observer's checks. Both families
remain in [Review](presentation-evidence-routes.md#reports-derived-from-earlier-publications).
Keep each path in its original role even when the bytes match.

Four additional Markdown files share one [published identity](findings-publication-links.md#match-the-report-bytes).
The [development log](development-log.md) lists both members of each pair
at lines 55548–55559 and 55745–55778.

| Stage | Directories containing `findings.md` |
| --- | --- |
| [Fixed synthesis](p612-complete-findings.md) | `p612-complete-findings-v3-pure` and `p612-complete-findings-v3-repeat-pure` |
| [Current publication](p612-current-findings-publication.md) | `p612-complete-findings-current-v2` and `p612-complete-findings-current-v2-repeat` |

The first publication observer missed nested checks. Preserve that failure
and its unobserved terminal counts. Only the corrected operations and their
separate [acceptance audit](p612-current-findings-publication.md#complete-acceptance-evidence)
establish the later decision. The earlier report still carries its historical
pending flags. The [timeout and failed schema check](findings-publication-links.md#follow-the-acceptance-decisions)
also remain on record. Repeated copies add no seeds.

## Export the addresses

For a separately authorized export, point `$runs` directly at the physical
`artifacts/runs` directory. Use absolute local paths on D: on Windows.
Choose a fresh `$new` under an existing parent outside the runs tree. Keep
the trees disjoint and quiescent. Avoid `..`, junctions, symbolic links
and hard-linked inputs. From the checkout root use

```powershell
python -B -m scripts.export_findings_locator --runs-dir "$runs" --output-dir "$new"
```

The exporter checks the 38 registered byte counts and SHA-256 values plus
all four Markdown files twice, using chunks of at most 64 KiB. Each pass
covers 1,617,769,106 registered bytes plus four reports of 1,305,992 bytes
each. The first fixed Markdown copy supplies rows. Registered records
receive byte checks only. The first pass precedes indexing. The second
follows the CSV and Markdown writes.

Require a successful exit and `manifest.json` written last (32 KiB maximum).
Check `schema` against `p612-findings-locator-v1`, inspect `python`, and match
`bytes` and `sha256` in `inputs` and `outputs` to the named files. Check
`rows.csv` (at most 1 MiB) and `index.md` (at most 64 KiB). Ordinary refusals
exit 2. Preserve partial files and failures. Use a fresh destination for any
later authorized export.

## Verify a row

1. Pick a table name and a local row. For example, `confirmation_cells`
   row `0` identifies the first data row of that table. The hypothesis
   and statement tables span multiple seeds. The other five tables offer
   family and seed ranges with both endpoints included.
2. Find that exact `table` and `row` in the CSV. Use `line` to navigate the
   Markdown source, counting from one. The table header and alignment line
   precede row zero. Use the ten section ranges to find prose and fenced
   blocks. Each runs from one heading to just before the next, including
   its final LF. Table data spans stop at the last row's closing pipe and
   include intervening line breaks.
3. For a byte check, use the unchanged UTF-8 report. Start at `offset` bytes
   from the beginning and take exactly `length` bytes. Keep both outer pipes
   and all spaces. Compare the span's SHA-256 to `sha256`. The next byte must be
   LF. The digest excludes that LF. Editor wrapping, CRLF conversion and
   character offsets can point to the wrong span.

Keep development and confirmation separate. The [interval guide](intervals-view.md)
distinguishes 105 intervals containing zero from eleven unavailable ones.
The [hypothesis map](hypothesis-crosswalk.md) keeps all four questions open.
Count [decisions and shared offers](activity-view.md) separately. A matching
row confirms a location in stored text. Scientific access gates remain in force.
