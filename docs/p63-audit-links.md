# Trace the P6.3 audits to their requests and results

The [saved-file check](p63-saved-identities.md) compares 60 files to the
register. This command asks whether each of the 20 historical audits names
the correct request and registered result for its own attempt. It opens only
the requests and audits among the study files. It takes the expected result
digest from the register.

## Check the links

With separate permission to read the 40 records, run from the checkout
root. Replace the example with the absolute local parent of the ten family
directories and their `-repeat` siblings.

```powershell
python -m scripts.check_p63_audit_links --runs-dir D:/Dev/studies/runs
```

Keep that tree stable. Use single-link regular files and physical directories
without `..`, symbolic links, junctions or other reparse points. The checker
uses the frozen register and verifies all 40 sizes and SHA-256 digests before
decoding any study JSON. The inputs total 429,607 bytes, at most 47,939 per
file. Duplicate keys and nonfinite numbers fail validation. On refusal keep
the stderr diagnostic and exit code. A partial set supplies no receipt.

## Read the two attempts separately

On success, stdout carries one JSON object with `register_blob`, `file_count`,
`byte_count` and `families`. Compare
`families["p63-sleep-factor-development"]["original"]` with the same family's
`repeat` record. The directory identifies the attempt. Compare each
`request_sha256`, `audit_sha256` and `result_sha256` with the corresponding
role in the 60-file receipt. Equal result hashes within a family add no
independent seeds.

Each audit binds its own request and result. The checker compares protocol,
manifest, seeds, work declarations, source and adapter hashes and worker
arguments across attempts. Start time, executable location, host details
and interpreter or NumPy versions may differ. Read each request's versions
separately. The complete original environment remains unknown.

Both development attempts reference the family's **original preflight** result
through `reference_sha256`. Parent development also records the three original
preflight file hashes in `reference_file_sha256`. The checker compares saved
source declarations without hashing current code. Use `manifest_sha256`,
`adapter_sha256` and `source_count` to identify the recorded configuration
and the scope of its source list.

## Interpret costs per attempt

- Keep planned updates and ceilings separate from recorded counters. Read
  `seed_count`, `cell_count` and the family's available work fields together.
  A planned count alone cannot establish actual optimizer work.
- `wall_limit_seconds` is the 120-second subprocess timeout.
  `elapsed_seconds` starts after the request write and includes launch,
  worker execution, result checks and the result write. It ends before
  writing the audit. It gives no per-arm time or CPU breakdown. The
  published pilot times in original and repeat order were about 0.355 and
  0.349 seconds for gating, then 0.507 and 0.503 seconds for replay.
- The [gating](p63-gating-pilot-companion.md) and
  [replay](p63-replay-pilot-companion.md) pilots lack RSS measurements.
  Replay buffer bytes describe array storage only. Leave pilot peak memory
  unknown. Later preflight and development audits report `process_rss` for
  the whole worker during sampling. Its start and peak are absolute bytes.
  Five-millisecond sampling can miss short peaks. Keep the configured limit
  separate from the highest observed sample.

The receipt omits private commands, paths and process IDs. Result cells,
scores, seed-level uncertainty and failure history need separate evidence.

The [presentation guide](presentation-evidence-routes.md) lists all ten
families under **Later**. Follow the family links for the saved cells
and comparisons. This check verified the links in all 20 audits without
opening the result bodies.

## Local readback

The [link check](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/1025#issuecomment-8280152015)
at `822eec08` verified all 20 audits. A separate comparison with the saved
identity receipt matched all 60 digests. All requests recorded Python 3.14.7
and NumPy 2.4.6. Recorded work agreed across each pair of attempts. For
example, schedule workers each executed 900 optimizer updates, combined
workers 1,530 and parent workers 576. These counts apply to each worker
separately. Four pilot attempts lack RSS. The largest of the 16 recorded
peaks was 66,109,440 bytes in the first combined development worker.

The local receipt `artifacts/runs/p63-audit-links-1025/stdout.log` has
22,917 bytes and SHA-256
`c2823fdbe62902b5b54bc20fb22aad7b7b004901c33ca4ae661df2f7a99f0ec4`.
The offline checker used Python 3.12.16 and opened no result bodies.
