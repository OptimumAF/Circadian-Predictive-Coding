# Matched native wake comparison on Fashion-MNIST

This fixed class-incremental study compares conventional backpropagation (BP), predictive coding (PC), neutral circadian predictive coding (CPC), and active wake-time CPC. It uses the same sixteen pooled pixels, 24 hidden units, ten-class prediction head, initial parameter bytes, incoming labels and exact row order for every arm. PC and the two CPC arms use two latent relaxations per update. BP uses cross-entropy SGD with momentum. There is no replay or sleep. The ten-class scorer receives no task ID or class mask.

The first 10,000 source rows are outside this study. The fixed development set contains 20 distinct images per class from the official TRAIN file and never enters fitting. The two official test files remain unused. The earlier conventional [rehearsal reference](fashion-mnist-continual.md) used a different row roster and projection. Its scores cannot be directly compared with these.

```sh
python -B -m scripts.run_fashion_mnist_wake_comparison --describe
python -B -m scripts.run_fashion_mnist_wake_comparison --source-directory <TRAIN-directory> --output <new-report.json>
```

### Fixed development accuracy

| Method | Initial old / new | Old prefix old / new | Endpoint old / new |
| --- | ---: | ---: | ---: |
| BP | 22% / 8% | 35% / 0% | 33% / 0% |
| PC | 22% / 8% | 22% / 0% | 22% / 18% |
| Neutral CPC | 22% / 8% | 22% / 0% | 22% / 18% |
| Active CPC | 22% / 8% | 22% / 0% | 22% / 18% |

BP learned some old-class predictions, lost 2 percentage points on those classes during the new phase, and recorded 0% new-class accuracy at the endpoint. PC reached 18% new-class accuracy with old-class accuracy at its initialization level. Neutral CPC matched every PC probability and native training diagnostic exactly. The active gate changed cross-entropy slightly with the same old/new accuracy at every checkpoint. Endpoint old/new cross-entropies were 2.19723/2.38379 for BP, 2.30055/2.30274 for PC and neutral CPC, and 2.30054/2.30277 for active CPC. This one fixed dose and class order produced no evidence that active gating improved accuracy.

The execution used Torch 2.14.0+cpu, one CPU thread, 96 completed learner calls and 2,880 TRAIN exposures. Each PC-family arm used 24 initializations, 48 latent steps and 72 output evaluations by its fixed native law. BP used 24 forward/backward SGD updates. These are different operations and do not match compute. All arms completed fitting before the 24 development calls over 2,400 exposures. There were no additional probe or final calls. Per-arm training timings in the report include owner setup and bookkeeping. BP ran first and may include one-time backend initialization. The sequential timings cannot establish algorithmic throughput.

The Windows host exited 0 in 4.878 s, with 4.152 s inside the app and 307,187,712 bytes peak sampled working set. The 35,661-byte report SHA-256 is `76868c74dd3bfdf4361ba0d14d7ec136ae5270ae7070b1e6a1417244ae941ca8`. [Issue #585](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/585) records the frozen command, complete results, and exact stage references.
