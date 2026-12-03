# #433 — Remove detached array copies from frozen BP checks

The frozen BP source guard now validates its live arrays using the same admission checks as snapshots. It compares the validated state with the already detached witness. The guard still checks owner identity on both sides of validation, reconstructs the policy after array checks and compares live array values. Public snapshot, fork and restore calls continue to detach parameter and momentum arrays. The production delta is confined to `src/core/continuous_bc.py` and `src/adapters/numpy_continuous_bc.py`.

## Allocation attribution

#432 recorded 1,363,060,608 bytes of selected state-copy traffic over 124 controls. #411 previously reached its selected-copy ceiling during a native readout. The frozen guard called `_snapshot` and discarded the eight arrays produced during admission. A literal D12/H64/A4 fixture isolated that operation from rollout and solver work. Each phase used 128 accepted calls on one manually constructed owner and counted detached payload at the core array validation boundary.

| Selected fixture measure | Baseline | Final candidate |
| --- | ---: | ---: |
| Guard calls | 128 | 128 |
| Arrays validated in guard | 1,024 | 1,024 |
| Detached numeric payload bytes in guard | 2,236,416 | 0 |
| Detached payload bytes in one public snapshot | 17,472 | 17,472 |
| Guard-only traced peak bytes | 22,474 | 6,250 |
| Instrumented guard wall seconds | 0.021349 | 0.021481 |
| Sampled process peak bytes | 40,157,184 | 39,485,440 |

The measured reduction is 17,472 bytes of detached payload per accepted guard at this shape. The fixture wall time was essentially flat. The guard still performs finite and equality checks, which have temporary allocations. Native latency, total allocated bytes and the fraction of #432's overall copy ledger attributable to this guard remain unmeasured. The existing scientific run and its costs retain their original scope.

## Focused verification

The physical checkout was `D:\Dev\Repositories\Circadian` at HEAD `6b0c3a0`. Project temp and lint/type caches were on D:. Attribution used `.venv/Scripts/python.exe -B - baseline` and `- candidate` with an inline `runpy.run_path` wrapper around `artifacts/runs/frozen-bp-guard-allocation-20261108/attribution.py` and a 10 ms `ProcessRssSampler`. The baseline and final candidate finished in 0.223 and 0.238 s including imports. The initial startup exited 1 before constructing state or calling the guard because I used `gripper` where binary-axis admission requires `normalized_gripper`. The protocol records the corrected startup before the rerun. The first candidate also measured zero detached bytes.

The focused command used `.venv/Scripts/python.exe -B -` with `pytest.main` and the same RSS sampler. It passed `-o addopts= -q -p no:cacheprovider` and these four selectors.

```text
tests/test_frozen_bp_guard.py
tests/test_full_network_fit_control.py::test_returned_solver_cannot_replace_or_corrupt_source_before_commit
tests/test_private_continuous_rehearsal.py::test_should_run_joint_rehearsal_through_original_delayed_runtime_and_keep_source_actor_separate
tests/test_private_continuous_rehearsal.py::test_should_capture_successful_native_return_before_refusing_post_native_mutation
```

The first candidate passed 20 tests. The final combined tree passed 21 in 1.17 s, with 1.456 s wrapper wall and 69,742,592 bytes sampled peak RSS. Literal guard checks cover malformed state, valid in-place edits, equal replacements during validation, final policy revalidation and public detachment. Existing targeted integration checks cover returned-solver corruption, successful private rehearsal and paid-result retention after failure. Across both invocations the instrumented fixtures counted 18 tiny full updates and solves, 64 training rows, 36 gradients and 128 gradient rows, 252 forward rows, and 882 selected snapshots with 254,016 payload bytes. The literal attribution and new guard cases use manually specified arrays. The fixture limits cover the named operations and selected payloads.

Scoped Ruff, format, mypy and Linux-target mypy passed on the two production files, the new guard tests and the attribution script. The final static checks took 3.102 s. Two initial tuple typing errors in the attribution script are preserved in `statics.log`. Static casts corrected those errors. The final guard also retains the original post-array policy reconstruction, covered by an added literal mutation case. The amendment preceded the final attribution and focused checks. `git diff --check` passed with line-ending notices on the pre-existing archival changes. The wider test suite, native simulator, CI, wheel and release qualification were skipped for this component change.

The lead self-reviewed the source, procedure and results. One independent read-only batch, 0.195 s and 3,159 output tokens, accepted the scoped validation, ownership, paid-result and allocation evidence. The peer reviewed the executed receipts without rerunning fixtures. The exception ended. All prior raw input and scientific allowances remain spent. [Local protocol and receipts](../../artifacts/runs/frozen-bp-guard-allocation-20261108/)

## Next action

The qualified #410 source solves known Pick 17/19/20. #432 measured rehearsal acquisition and retention with a negative reserved-24 transfer result. Determine whether the unchanged #410 source already has an equivalent read-only inner-guard reference. If a reference is missing, inspect the existing restore and executed TS12 guard evaluator and freeze the two predeclared resets 31 and 37 before any input or simulator access. The result would separate baseline transfer from future adaptation effects. Reliable transfer, return-context recovery, CPC, whole-workload resource qualification and release remain open. [#434](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/434)
