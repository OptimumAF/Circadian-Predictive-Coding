# Timing one fixed-feature role

The [fixed-view CPU fixture](fixed-feature-reuse.md) can pass a fresh
`FeatureTiming()` to `_materialize_role_features(..., timing=timer)` for
each attempt. Read `timer.snapshot()` even on failure. The observer stores
counters and dtype strings. Its single-use limit keeps train, guard and
validation totals separate, including after an initial clock failure.

The role clock starts inside the seeded CPU RNG fork. It includes gradient
suppression, iteration, bookkeeping and tuple construction. The caller pays
for the RNG fork, setup and restoration outside that clock. Ordinary matched
head calls keep the original materializer. The existing final-test guard and
benchmark records have no dependency on observations.

| Stage | Work inside each interval |
| --- | --- |
| `role` | Entire collection, including the nested intervals and overhead |
| `iterator` | Create the loader iterator |
| `load` | Request one batch, including the last request that detects exhaustion |
| `transfer` | Move input images to the requested device |
| `forward` | Call the frozen backbone |
| `return_cpu` | Detach features and labels and make both contiguous on CPU |

Each stage records total `inclusive_ns` from a monotonic nanosecond clock.
The role and each device operation synchronize CUDA immediately before
reading each boundary. CPU calls require no device barrier. Synchronization
can change overlap, so treat observations as instrumented costs. Adding
the role and its nested intervals would count the same work twice.

For each stage, `attempts` equals `returns + raised + exhausted`. The last
loader request increments `exhausted` and contributes elapsed time. An
opening boundary failure stops the call before an attempt. A closing
boundary failure preserves the operation outcome and contributes no
duration for that interval. Both increment `timing_errors`. If the operation
also failed, its original exception propagates. Discard incomplete timings
when comparing costs.

`batches` and `examples` cover completed pairs, using the label count in
each batch. `input_bytes`, `feature_bytes` and `label_bytes` sum the logical
tensor payloads of those same pairs, including a short final batch.
These totals can include aliases and CPU transfers that perform no copy.
Use separate measurements for allocator peaks or physical bus traffic.

`batch_dtypes` follows the same completed batches in loader order. Each entry
records the loaded `input`, returned CPU `feature` and returned CPU `target`
storage dtype as a string or `null` when absent. Equal byte counts can hide a
change of type. Each snapshot owns its entries. Reading this metadata inside
the role adds no clock or synchronization boundaries. Arithmetic precision,
autocast and compilation behavior require separate evidence.

Run the scripted boundary checks from the project root with
`python -m pytest -q tests/test_matched_feature_timing.py`.
The isolated storage checks live in `tests/test_matched_feature_dtypes.py`.
