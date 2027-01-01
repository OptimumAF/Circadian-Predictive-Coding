# OptDigits continual-learning baseline

```powershell
python -m scripts.run_optdigits_continual --describe
python -m scripts.run_optdigits_continual --source D:/path/to/optdigits.tra --output D:/path/to/new-report.json
```

The [original attempt](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/503)
failed when the stream refused the replay cap before the first update.
It consumed the one allowed run. These commands document the interface.
Any further real-data invocation needs separate explicit authorization and
a new output path. The stream checks use invented rows and a scripted learner.

The frozen input is the exact 563,639-byte `optdigits.tra` file.
The protocol used only the [UCI training source](https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/optdigits.tra).
Its SHA-256 is `e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd`.
The original writer-disjoint test file stays outside the workflow. Data are
from Alpaydin and Kaynak, *Optical Recognition of Handwritten Digits* (1998),
UCI Machine Learning Repository, CC BY 4.0. [Dataset and citation](https://doi.org/10.24432/C50P49)

This is a domain-incremental stream with one ten-class perceptron, zero
initialization, and no task or domain identifier in the input. Phase A uses
the original 8×8 features, phase B rolls each image two columns to the right,
and the return uses new unshifted rows. Exact duplicate raw feature rows are
removed before allocating disjoint TRAIN and development inputs. All 36
updates use the existing application stream with a two-tick label delay.
The serving actor stays frozen. There is no replay or publication.

Development accuracy and clipped cross-entropy are scored after the TRAIN
stream closes, using preserved checkpoints at updates 0, 12, 24, and 36.
The report identifies all rosters, includes arrival and application receipts,
and records observed work and resource limits. The two development sets come
from the original TRAIN source. Their results carry no writer-disjoint final
evaluation or predictive-coding comparison.

## Reading an interrupted attempt

The command reserves a new destination before it reads the source. Check the
exit code and JSON `status` together. A successful command returns 0 with
`complete`. A recorded failure returns 1 with `incomplete`. Existing files
are never overwritten. A file-system error can prevent writing a receipt.

The `work` ledger separates several boundaries.

- TRAIN calls and rows count as attempted when the learner receives a batch
  and completed when the call returns. If a call raises halfway through, the
  report counts the entire input as attempted. Its internal work is unknown.
- `charged_training_updates` counts budget charges. A late resource check can
  stop the stream after charging an update, before `stream_completed_updates`
  advances. A missing counter means that boundary was unavailable.
- Development calls follow the same attempt and return convention. A prediction
  can return before the scorer fails. Use only complete reports for comparisons.

If the full report exceeds 256 KiB or cannot be encoded as strict JSON, the
CLI emits a smaller incomplete receipt with the protocol, work ledger, failure
reason and `output_error`. It omits scores and the large row and stream records.
The fallback keeps only known counters and RSS fields. Counts must be
nonnegative native integers below `2**63`. Seconds may also be finite, nonnegative
native floats in that range. Invalid entries become `null`. An unusable
ledger is `null` rather than a set of zero charges. The compact form keeps the
prior reason only for plain text of at most 1,027 characters. It makes no
additional learner calls.
