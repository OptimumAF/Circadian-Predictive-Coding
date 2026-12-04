# Class-incremental Fashion-MNIST reference

This fixed CPU comparison measures the trade-off between retaining old classes and learning new ones under the same total update and row budget. One ten-class perceptron learns classes 0–4 first, then classes 5–9. Predictions receive neither a task ID nor a class mask. The two continuations share the fitted old prefix, the update law, and 20 new-class images per batch. Another 20 rows per batch are either additional distinct new-class images or previously used old-class images. The current-only arm therefore sees twice as many new images as the rehearsal arm.

## Reproduce the scope

Obtain the two TRAIN gzip files from the [pinned official Fashion-MNIST release](https://github.com/zalandoresearch/fashion-mnist/tree/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion). The runner verifies the publisher's MD5, fixed SHA-256, and IDX layout for both files. It uses their original names and never accepts the official test files. Keep downloaded data and reports outside the source tree.

```sh
python -B -m scripts.run_fashion_mnist_continual --describe
python -B -m scripts.run_fashion_mnist_continual --source-directory <TRAIN-directory> --output <new-report.json>
```

Fixed 2×2 average pooling yields 196 features. Roster construction rejects duplicate pooled images across the selected rows, uses the first 20 eligible rows per class for development, then allocates the next 48 per old class and 96 per new class to TRAIN. The seed-17 positional order is shared between the arms. The experiment fits both endpoints before scoring any development row. It uses the same 100 examples per class group at initialization, after the common prefix, and at both endpoints.

## Fixed development observation

| Snapshot | Old accuracy | New accuracy | Old cross-entropy | New cross-entropy |
| --- | ---: | ---: | ---: | ---: |
| Before fitting | 20% | 0% | 2.3026 | 2.3026 |
| After old TRAIN | 64% | 0% | 6.5110 | 25.0407 |
| Current-only | 0% | 79% | 26.6326 | 2.4665 |
| Old-TRAIN rehearsal | 65% | 59% | 7.3634 | 5.9710 |

Old-TRAIN rehearsal retained 65 more old-class correct answers per 100 and achieved 20 fewer new-class correct answers per 100 than current-only training. The one-point change from the old prefix to the rehearsal endpoint is a descriptive result on this fixed development set. Cross-entropy uses the existing scorer's probability floor of 1e-12. This single order and development roster support no claim about final test accuracy, seed variability, or predictive-coding and circadian mechanisms.

The single Windows CPU execution completed 36 training calls with 1,200 row exposures, including 240 old replay exposures. The eight development calls used 800 row exposures. The saved roster contains 720 distinct TRAIN images and 200 distinct development images with zero overlap. Exit 0, host elapsed 0.4445 s, application elapsed 0.2305 s, sampled peak working set 81,264,640 bytes. The Windows launcher PID was 18968 and the measured Python PID was 38428. The 29,533-byte report SHA-256 was `57d2a1d1564bb4ab343e93f374da3621a6faab9e09550ebcdb09757df9e79964`. The source pins, exact run limits and local receipt locations are recorded in [issue #581](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/581).
