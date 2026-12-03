# OptDigits continual-learning baseline

```powershell
python -m scripts.run_optdigits_continual --describe
python -m scripts.run_optdigits_continual --source D:/path/to/optdigits.tra --output D:/path/to/new-report.json
```

The runner requires the exact 563,639-byte `optdigits.tra` file. Download just
that file from the [UCI training source](https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/optdigits.tra).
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
