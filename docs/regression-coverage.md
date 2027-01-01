# Regression coverage for the continual learning examples

[Phase 9.2](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/730)
covers ten risks with a small CPU selection. The 90 cases below passed on
Windows with Python 3.11 base dependencies and Python 3.14 in the CPU
environment. Both reports had the same case IDs and zero skips. This
selection exercises NumPy and scripted ports. The separate Torch CPU
job checks native heads and feature banks.

| Risk | What the checks verify |
| --- | --- |
| Leakage | The [arrived runner](../tests/test_continual_arrived_runner.py) blocks future roles and isolates training from outer labels. A [contaminated phase A checkpoint](../tests/test_continual_bounded_replay.py) fails before training. |
| Matched initialization | [Stream construction](../tests/test_bounded_inference_stream.py) passes identical hidden and output weights and biases to the three scripted learner ports. |
| Model order | The arrived runner reverses the model order and compares each serialized model, guard decisions and access counts. Elapsed times are excluded. |
| Mathematics | Both binary [local updates](../tests/test_local_gradient_contracts.py) match independently calculated batch-mean partials at fixed latent state. |
| Zero structural changes | [Component sleep](../tests/test_numpy_sleep_components.py) can still reset chemicals, replay or apply homeostasis with no splits or prunes. |
| Topology | [Malformed histories and payloads](../tests/test_coupled_topology.py) are refused at restore. |
| Replay bounds | [Prefix tests](../tests/test_replay_retention_prefixes.py) compare the actual retained identities and sizes to independent whole-prefix selections. |
| Rollback and resume | [Publication rollback](../tests/test_serving_promotion.py) restores the previous serving bundle. Interruptions in either phase of bounded replay resume to the uninterrupted report. |
| Configuration | The [toy CLI](../tests/test_toy_experiment_config.py) preserves the flagged configuration and saves the actual bounded-run configuration. |
| Artifact validation | The [offline memory demo](../tests/test_taskspace_memory_demo.py) refuses duplicate keys, nonfinite scores and invalid selectors, and checks the work used by accepted fixtures. |

## Why check every prefix

A final count can hide a wrong eviction or an aliased array. With seed 179,
the fixture sends duplicates, opposite labels for one input, and reversed
batches through six boundaries. It mutates caller buffers after storage
and snapshots after two restores. The reference recomputes the most recent
distinct IDs or the lowest content or seeded ranks from all rows seen so far.
A row occupies 24 array bytes. The 23-byte limit admits no rows, and the
95-byte limit admits three even when seven examples are allowed. These
limits describe retained array payloads. Metadata and process memory are
separate costs. No optimizer step is needed for the new properties.

## Run from the checkout

Keep the memory demo module whole. Its teardown verifies total work across
the fixture. A refusal-only selection produced 60 passing calls and a teardown
failure because none of the expected three constructions took place.
The complete selection preserves that assertion.

```powershell
$cases = @(
    'tests/test_replay_retention_prefixes.py'
    'tests/test_continual_arrived_runner.py::test_should_seal_future_and_final_roles_until_their_arrivals'
    'tests/test_continual_arrived_runner.py::test_should_preserve_each_trained_model_state_when_order_reverses'
    'tests/test_continual_arrived_runner.py::test_should_ignore_outer_label_changes_during_training'
    'tests/test_bounded_inference_stream.py::test_should_forward_the_prespecified_policy_and_identical_initial_parameters'
    'tests/test_local_gradient_contracts.py::test_binary_model_step_uses_batch_mean_held_state_partials'
    'tests/test_numpy_sleep_components.py::test_zero_structural_budgets_still_reset_numpy_chemical_only'
    'tests/test_numpy_sleep_components.py::test_zero_structural_budgets_still_run_numpy_replay_only'
    'tests/test_numpy_sleep_components.py::test_zero_structural_budgets_still_run_numpy_homeostasis_only'
    'tests/test_coupled_topology.py::test_should_reject_invalid_history_without_mutating_source'
    'tests/test_coupled_topology.py::test_should_validate_complete_native_payload_on_restore'
    'tests/test_continual_bounded_replay.py::test_bounded_replay_checkpoint_resume_matches_uninterrupted_report'
    'tests/test_continual_bounded_replay.py::test_phase_a_resume_rejects_future_phase_replay_before_training'
    'tests/test_serving_promotion.py::test_should_commit_all_supported_state_and_restore_exact_prior_bundle'
    'tests/test_toy_experiment_config.py::test_should_preserve_complete_flagged_toy_config_identity'
    'tests/test_toy_experiment_config.py::test_should_save_full_baseline_config_used_by_bounded_actual_run'
    'tests/test_taskspace_memory_demo.py'
)
python -B -m pytest -p no:cacheprovider -o addopts= -m "not prospective_native" --tb=short -q @cases
```

These checks cover specific contracts. They do not establish accuracy gains,
GPU parity, release readiness or a passing full suite.
