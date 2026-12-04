# Native adapter stream example (R3.8)

Run from the repository root using the normal NumPy development environment:

```powershell
python -m scripts.run_native_stream_demo --seed 23
```

The command prints one JSON report and needs no remote service, dataset download,
GPU, environment variables or optional benchmark packages. Redirect stdout to a
new file to retain a run. Seeds are explicit nonnegative 32-bit integers; the
default is 23. There is no parameter search or automatic winner selection.

## What runs

Both `BackpropLearner` (a native gradient binary head) and `CircadianLearner`
consume the same fixed four synthetic rows, binary labels and logical schedule.
Each uses input width 2, hidden width 4, seed 23 by default, learning rate 0.03,
and a separate four-update `ToyBudgetSession`. CPC retains its native two latent
inference steps at inference learning rate 0.2. These are existing adapter
settings, not new learning equations or a compute-matched scientific comparison.

| Tick | Observation | Label arrives / candidate update |
|---|---|---|
| 0 | s0 | none |
| 1 | s1 | none |
| 2 | s2 | s0 |
| 3 | s3 | s1 |
| 4 | none | s2 |
| 5 | none | s3 |

Actor predictions are recorded before each tick's arrival/update work. They use
the same fixed **unlabeled probe batch**, including rows not yet registered as
training observations. This is a training integration example, not strict online
evaluation. No final evaluation split or scoring data enters this path. The
actor remains `actor-0`; the detached `candidate-0` learns only after labels
arrive. The final candidate snapshot is restored into a separate adapter for
prediction through the public native state interface. Runtime internals are not
read or modified.

The report retains four diagnostics per method with their native definition IDs.
Backprop BCE and CPC's native energy are different quantities: do not rank them.
Equal training arrivals and update counts do not imply equal compute, replay
storage or optimization objectives. There is no sleep, replay training, topology
change, promotion, checkpoint persistence or latency measurement in this example.
CPC may retain its normal wake replay memory; that does not grant another update.

## Separate versions

Use `--scenario coupled-neutral` for the same delayed-label orchestration with
the new coupled PC/CPC objective. Its owned adapter preserves complete native
CPC chemistry, gates and wake counts. See [the coupled ports guide](coupled-learner-ports.md)
for the full state contract and additional native adaptation fields in its JSON.

Use `--scenario matched-baselines` for BP, PC and neutral CPC with exact shared
initial tensors and stable feedforward BCE at two hidden layers. Its protocol is
`matched_binary_adapter_stream_v1`; initial arrays and latent-step counts are
included. See [the matched baseline guide](matched-backprop.md). Full training
objectives and work differ; the report does not rank native diagnostics.

- `schema_version: 1` versions the presentation report.
- `protocol_id: native_adapter_stream_v1` identifies this fixed stream.
- Per-method `experiment_state.format_version: 1` describes the logical cursor
  (`next_tick: 6`) and completed updates (4).
- Per-method `model_state` identifies actor and candidate versions and the actual
  native snapshot format: backprop 1, CPC 2.

Full native snapshots stay in memory. The JSON contains version metadata and
observations, **not a resumable checkpoint**. Version identifiers provide local
traceability and do not authorize promotion or reusing spent runtime budgets.

## Boundaries and extension

```text
scripts/run_native_stream_demo.py       argument parsing and JSON presentation
src/adapters/native_stream_demo.py      fixed composition of native adapters
  -> src/app/actor_shadow.py            existing ownership and arrival runtime
  -> src/adapters/numpy_learners.py     existing native gradient/CPC state ports
tests/test_native_stream_demo.py        real native paths and CLI behavior
```

Why this: reusing the existing ports makes the example runnable without adding
another runtime, source loader or audit prerequisite. Dependencies continue inward;
no core or app module imports this example. See [learner ports](learner-ports.md)
for complete state ownership, native diagnostics and how to implement a new
adapter. A new model adapter should prove fork/snapshot/restore isolation and
native update parity before sharing this orchestration. New schedules or learning
comparisons need their own protocol and evaluation-isolation decisions.

## Focused checks


### Exercise serving across repeated refusals

```powershell
python -m scripts.run_native_stream_demo --scenario promotion-rejection-soak --seed 23
```

The native BP shadow consumes 24 delayed two-row TRAIN packets in each of
A, B and returning A. Context B reverses the binary labels. The serving
actor answers before and after each fixed resource-guard refusal. Guard
batches use separate rows. The guard must leave the entire serving snapshot
and cache unchanged. The post-refusal call must return the same prediction
from the original cache. Serving never hands off to the trained candidate
in this scenario.

The report retains the attempt and return state for every TRAIN packet and
serving call. It reports p50 and p95 separately for regular cache hits and
misses. At each phase endpoint, four separate development rows are evaluated
with fixed A and B labels by both the deployed actor and private candidate.
The development reads are separate from regular serving latency.

One finite local run allows 72 updates, at most 72 retained experience
identities, two cache entries and no replay or consolidation. The runtime
checks a 20-second body limit and 256 MiB sampled RSS. The report stays
incomplete and the CLI exits with status 1 if an operation fails. This
scenario exercises sequential availability through actual local refusals.
Concurrent contention, process restart and service-level guarantees need
their own evidence. See [prior in-process faults](runtime-failure-sequences.md)
for distinct checkpoint and consent coverage.


#### Observed seed-23 result

All 72 two-row updates and all 72 resource refusals returned. The guard
preserved the actor's entire serving snapshot on each trial. All 144
regular requests returned, and the three four-row development requests
also returned. With 72 observations per cache class, hit p50/p95 was
14.8/19.2 µs and miss p50/p95 was 26.6/42.6 µs for the local serving
call. The run took 0.808 seconds on the host and peak sampled RSS was
50,593,792 bytes.

| Endpoint | Deployed A/B correct | Private A/B correct | Private A/B Brier |
| --- | ---: | ---: | ---: |
| A | 4/4, 0/4 | 4/4, 0/4 | 0.09708, 0.47934 |
| B | 4/4, 0/4 | 2/4, 2/4 | 0.26255, 0.23889 |
| A return | 4/4, 0/4 | 4/4, 0/4 | 0.14085, 0.39206 |

The frozen actor already answered all four A rows correctly. The
private candidate partly adapted to B while losing two A responses,
then regained those A responses and lost both B responses. These
four fixed rows do not establish generalization or B retention.
[Fixed protocol and resource limits](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/532#issuecomment-7393549018).

### Inspect a rejected candidate

```powershell
python -m scripts.run_native_stream_demo --scenario promotion-rejection --seed 23
```

This additional scenario performs one real backprop update, then calls the
existing serving promotion controller with two disjoint, arrived `inner_guard`
batches. A **zero serialized-state-byte allowance** is declared before the run
to exercise refusal. It is fault injection, not a tuned promotion policy or
learning comparison. Neither batch is training or final-evaluation data.

The JSON includes the actual guard policy, utilities, resource measurement,
decision reasons and sample identities. It verifies the complete serving snapshot
is unchanged and serves again from the original cache/version. Resource bytes
mean trusted local pickle encoding length, not RAM/RSS. Latency uses the real
local clock and may vary; no latency or learning advantage is asserted. Pickle
is used only to encode trusted local snapshots, never to decode external input.

Application callers can inspect the same refusal without reevaluating:

```python
from src.app.serving_promotion import PromotionRejected

try:
    ticket = controller.prepare(runtime, new_guard, old_guard,
                                now=now, training_ids=training_ids)
except PromotionRejected as error:
    report = error.report
    print(report.decision.reasons, report.evidence)
```

`PromotionRejected` remains a `ValueError` with the existing rejection message.
Each `.report` read is detached, and ordinary trusted local exception pickling
retains the report. A rejected report grants no serving ticket or permission.
Invalid roles, overlapping IDs and other invalid requests keep their existing
validation errors. Unexpected native errors still propagate.

### Commands

```powershell
python -m pytest -q tests/test_native_stream_demo.py tests/test_actor_shadow.py tests/test_experience_inbox.py tests/test_numpy_learner_ports.py tests/test_learner_step.py
python -m ruff check src/adapters/native_stream_demo.py scripts/run_native_stream_demo.py tests/test_native_stream_demo.py
python -m ruff format --check src/adapters/native_stream_demo.py scripts/run_native_stream_demo.py tests/test_native_stream_demo.py
python -m mypy --follow-imports=silent --no-incremental src/adapters/native_stream_demo.py scripts/run_native_stream_demo.py tests/test_native_stream_demo.py
```

These checks demonstrate software behavior and affected integration boundaries.
They do not establish repository-wide release readiness or a circadian advantage.

## Finite wakes across two live publications

Run the fixed native BP ownership example.

```powershell
python -m scripts.run_native_stream_demo --scenario finite-wake-publication --seed 23
```

Both generations use the same lifetime clock, serving gate, and wait/wake
envelope. An active serving lease defers the first wake on each arrived packet.
The next wake trains that packet once. Each candidate publishes through the
standard guards. Handoff preserves the paid decisions, and the retired owner
rejects an old-version observation.

The fixed run completed six decisions, two lease deferrals, eight TRAIN rows
in two native updates, and six real serving requests across three generations.
Both guards measured improved utility on the held-back rows. A further wake
after the quota was spent was refused and generation two continued to serve.
This example checks ownership and service availability with a shared sign
rule. Continual retention and concurrent throughput require separate evidence.

## Native sleep rejection and wake recovery

```sh
python -B -m scripts.run_native_stream_demo --scenario sleep-rejection-soak --seed 23
```

This scenario uses the existing NumPy component-sleep adapter and a stable actor. It trains one two-row batch when its labels arrive. A fixed zero-byte proposal budget then rejects two real private sleep preparations. The existing attempt quota refuses the next 62 requests before native work. A second two-row batch wakes successfully after the refusals. Its labels also arrive two ticks after observation. The candidate state changes only during the wakes, and the actor remains available at its original version.

The fixed run completed 65 serving predictions and two wake updates. Both native proposals were 5,450 serialized bytes and neither committed. Host elapsed was 0.6672 s, with 0.03694 s inside the scenario and 52,088,832 bytes peak sampled working set. The fixed-request p50 and nearest-rank p95 were 17.3 and 29.7 microseconds on that host. This is sequential engineering fault-injection evidence from one bounded run. The report contains no concurrency throughput, comparative learning or long-duration claim. [Protocol and receipt](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/588)
