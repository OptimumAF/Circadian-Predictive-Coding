# Shared linear state at the serving boundary

`src.adapters.linear_fit_serving` binds the existing complete `LinearFitSnapshot`
to `PromotableActor`, `ServingPromotionController` and the existing typed serving
slot. It adds no learner, fit, runtime, replay authority or publication policy.
The updated checkout exposes the ordinary mode explicitly:

```text
python -m scripts.recurring_ticket_workflow_example --method linear_fit --context-return --train-update minimum_change --replay coverage --replay-joint joint --shared-serving --output NEW.json
```

This checkout command trains a learner and requires a separately frozen local
budget. The [software review](reports/shared-linear-publication-20261031.md)
covered 59 checks per platform, including a scripted serving lifecycle. The
[later native attempt](reports/shared-linear-published-native-20261031.md)
observed publication and rollback, then failed while writing the public report.
That attempt is spent. The [output repair](reports/shared-linear-output-20261031.md)
passed model-free checks. A successful end-to-end native command and independent
final checks of the live owner and generation remain unverified.

Use `--replay-joint current_only` for the equal-row control. Serving and joint
replay are both opt-in. The command rejects conflicting private, reserved,
contextual, adaptive or catalog modes before reading data.

With an existing declared live actor, fixed `DecisionFeatureSpec` and request:

```python
from src.adapters.linear_fit_serving import LinearFitServingPredictor

reader = LinearFitServingPredictor(actor, spec)
observed = reader.serve(request)
# observed.generation, actor_version, completed_updates identify the actual slot.
result = observed.result
work = reader.native_work
```

Each call uses one detached complete actor slot from the existing serving lock.
The reader owns its original schema, validates exact shared geometry/model/counts,
and calls the unchanged frozen linear typed reader. Fitted and unfitted costs stay
separate. A lost typed return still pays completed native work; the existing
serving fault latch refuses later requests. No candidate read implies promotion.
Caller changes to its original schema do not alter the bound reader or guard.

`categorical_guard(spec, clock)` supplies the existing evaluator with shared-state
geometry validation and complete canonical record bytes/digests. The controller
still enforces arrived, disjoint `inner_guard` IDs and all existing promotion
criteria. Guards do not become TRAIN or replay. The caller must budget and record
their model reads/copies/latency/resource work; no fresh authority is granted by
constructing a guard. `build_linear(state)` constructs an unfitted owned learner;
the existing evaluator/controller restores the validated complete state. Snapshot
bytes are compact validated JSON including fit evidence and counters, not heap,
temporary copies, process RSS or compute. Contextual adapters retain their original
validation and refuse shared states; the shared adapter refuses contextual states.

The [first software increment](reports/shared-linear-serving-20261031.md) qualifies
direct tiny-fit publication, refusal, changed-candidate rejection, versioned typed
reads and exact rollback. One two-row fit per test invocation is real numerical
work. That first increment qualified direct ports. The subsequent
[ordinary integration](reports/shared-linear-publication-20261031.md) qualifies
original consent/budgets/clocks, source/replay/paid evidence, shared gate, guarded
publication, typed serving and exact rollback with scripted source fits. Its
59qualified checks/platform include original-budget replacement refusal before
and during actual guard reads. No native task-quality or release proof follows.
The [ordinary candidate comparison](reports/ordinary-shared-joint-comparison-20261031.md)
remains separate fixed-template evidence; its actor was never promoted.

Focused developer command: `python -m pytest -q tests/test_linear_fit_serving.py`.
It performs one genuine two-row fit, plus guard and typed reads, and needs its own
development budget. The retained bounded runner/receipts under
`artifacts/runs/shared-linear-serving-20261031/` are evidence, not an allowance to
repeat them. Scope lint/format/types to the adapter, existing context guard helper,
test module and retained checker. The ordinary mode binds the actor and16fit
admission gate at source birth, then pauses fitting before fixed TRAIN-derived
inner guards (packets4/0, disjoint IDs, original policy thresholds). Source12wake/
30s512MiB and replay72row/30s512MiB remain separate original authorities. A source
clock check advances only its observed clock field. Unknown guard/read/commit/
rollback returns stop without adopting a changed actor. Known denied admission
adds exactly its own reason counter; other counter changes refuse.

The nested report retains generation0→1→2, publication/rollback receipts,
measurement delegate attempts/returns/rows, typed/native work and every task
outcome. Guard measurements include clock/copies; failed physical prediction
work remains separately observed or unknown. The plain published learner has no
source-check closure. Legacy actor_unchanged compares final restored model/version;
the nested generations record temporary publication. This is cooperative local
serving, not an arbitrary-code sandbox or release guarantee. No saved report
becomes live authority.

The [partial report from #365](reports/shared-linear-published-native-20261031.md)
records four ordinary successes and four successes after one stale revision
each. All four revoked commits were refused. All four tasks failed after
rollback to the original model. A duplicate serving record pushed the JSON
over 512 KiB. The CLI left only its reserved `{}` file. The observer never
compared the CLI bytes with the captured report or verified the final live
owner and generation.

Complete reports now keep one full `shared_serving` record when it exactly
matches trusted preserved work. Incomplete, corrupted, changed or close-failed
reports retain detached `shared_serving_preserved_work` as before. The existing
512KiB limit and overwrite protection remain. All distinct episodes, receipts,
negative outcomes and costs are retained; only an exact redundant copy is omitted.
The [#366 output repair](reports/shared-linear-output-20261031.md) uses
model-free checks of the actual finally block, encoder and CLI. It does not
retrospectively turn the failed native command into a pass. The software fixtures
grant no new model or native allowance.
