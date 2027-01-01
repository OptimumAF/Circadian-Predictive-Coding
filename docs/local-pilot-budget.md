# First local pilot resource preflight

Budget ID: `local_small_head_pilot_budget_v1`. This new planning interface is
independent of model objectives. It does not launch training, download weights,
select evaluation data, change permissions, or enforce measured runtime use.
Existing scientific protocols and exhausted budgets retain their original scope.

| Planned resource | Default and maximum |
| --- | ---: |
| Wall duration | 60 seconds |
| Training updates | 512 |
| Simulated environment steps | 1,024 |
| CPU threads | 1 |
| Process memory | 256 MiB |
| Replay storage | 1 MiB |
| Downloaded model bytes | 0 |
| Output and temporary storage | 32 MiB |
| GPU memory | 0 |

Only local execution, simulated environments and CPU devices are accepted.
Every excess is reported together. Counts/bytes must be nonnegative integers;
threads/process memory must be positive; duration must be positive and finite.
These fixed caps cannot be overridden through request arguments.

Why this: a small NumPy decision head needs neither a pretrained model nor an
external dataset. The generous host resources do not justify a large first run.
On 2026-10-06 the host exposed20 logical CPUs,68,399,599,616 RAM bytes and an
NVIDIA RTX3080 with10,240MiB VRAM. WSL exposed20 CPUs and32,711,224KiB RAM.
No GPU computation is used by the preflight or its validation.

From the repository root:

```powershell
python -m scripts.run_local_pilot_preflight
python -m scripts.run_local_pilot_preflight --training-updates 513
python -m pytest -q tests/test_local_pilot_budget.py tests/test_local_pilot_cli.py
python -m ruff check src/core/local_pilot_budget.py src/adapters/local_pilot_cli.py scripts/run_local_pilot_preflight.py tests/test_local_pilot_budget.py tests/test_local_pilot_cli.py
python -m ruff format --check src/core/local_pilot_budget.py src/adapters/local_pilot_cli.py scripts/run_local_pilot_preflight.py tests/test_local_pilot_budget.py tests/test_local_pilot_cli.py
python -m mypy --platform linux src tests scripts
python -m mypy --platform win32 src tests scripts
```

The first command emits accepted JSON and exits0. The second emits rejected JSON
and exits2. Neither creates a run artifact. Byte flags use bytes, not MiB.
Argparse rejects malformed flags; validly parsed resource refusals contain JSON.
No environment variables or dependencies are added.

`src/core/local_pilot_budget.py` owns immutable request values, validation and
typed excess errors. `src/adapters/local_pilot_cli.py` translates flags to those
values and presents JSON/status; the script delegates to the adapter. Dependency
direction is script → adapter → core; core uses only the standard library.
There is no app/infra execution path in this increment.

Extend safely by versioning an evidence-backed policy and its boundary tests,
then composing a separate measured execution port in R3. A planned request does
not prove wall/RSS/storage enforcement. Do not connect a learned controller until
the executor owns non-overridable limits and the separate promotion/safety gates.
Keep a native ranking/contrastive/world-model/diffusion objective in its adapter;
an explicit PC-objective experiment must carry its own protocol/version.

## Compare two simulated routing plans

Use `--routing-comparison` to describe the current process and one proposed
alternative on the same simulated tickets. Supply one JSON argument of at
most 2,048 ASCII bytes. Use synthetic aggregates only. Omit ticket content,
identifiers, names and operational records. The four required fields are
`cases`, `service_window_seconds`, `incumbent` and `candidate`. One case uses
one simulated step, so set `--environment-steps` to the shared positive case
count. Declare a different `method` for each arm. Choose from `manual`,
`fixed_rules`, `no_learning`, `scheduled_rehearsal`, `retrieval`, `calibration`
and `guarded_updates`.

This example calls the same parser directly to preserve JSON quotes across
shells. It uses synthetic values to check the arithmetic.

```python
import json
from src.adapters.local_pilot_cli import run_preflight

current = dict(
    method="fixed_rules", label_events=10, labeled_cases=8, corrected_cases=2,
    late_corrections=1, misroutes=3, review_seconds=90, cpu_ms=200,
    gpu_ms=0, compute_cents=None, p95_route_ms=250, downtime_seconds=0,
)
candidate = dict(current, method="guarded_updates", cpu_ms=800, review_seconds=75)
plan = dict(cases=20, service_window_seconds=3600, incumbent=current, candidate=candidate)
run_preflight(["--environment-steps", "20", "--routing-comparison", json.dumps(plan)])
```

Read `routing_comparison.candidate_minus_incumbent` in each field's original
units. This fixture adds 600 CPU milliseconds and removes 15 review seconds.
Both compute charges remain unknown. Positive differences show additional work
or incidents when the field measures a burden. The output preserves each
direction and supplies no overall score.

### Count the same work

Each metric is required in both arms. Supply a nonnegative integer below
2⁵³ or JSON `null` for unknown. Zero is an explicit estimate. Either arm's
unknown makes the corresponding difference null. The service window is a
positive whole number of simulated seconds shared by the two arms.

| Fields | Common definition for the two estimates |
| --- | --- |
| `label_events`, `labeled_cases` | Count human routing labels, including revisions, then distinct tickets with at least one label. When both counts are known, either both are zero or both are positive. Replaying a stored label adds no new label event. |
| `corrected_cases`, `late_corrections` | Count distinct tickets with a human correction. The late subset first receives a correction after the service window closes. Use the same follow-up horizon for both arms. |
| `misroutes` | Cases whose first route was wrong, including cases fixed later. Include manual fallback in both arms. |
| `review_seconds` | Total person-seconds of review, correction and fallback work. Parallel reviewers contribute separately. |
| `cpu_ms`, `gpu_ms`, `compute_cents` | Total CPU thread time, GPU active time and separately estimated compute bill in US cents for processing the cohort, including updates. Supply the bill directly. |
| `p95_route_ms` | Nearest-rank 95th percentile across the same cases from intake to completed routing, including queue, review, retries and fallback. Use null if any completion time is unavailable. |
| `downtime_seconds` | Seconds in the service window when the routing service is unavailable. Count overlapping outages once, including time covered by manual fallback. |

### Read the compute check

The [comparison](../src/core/local_pilot_comparison.py) validates the original
local request first. Its service window describes the simulated queue.
The local computer still has at most 60 wall seconds and one CPU thread.
Only the candidate is subject to that envelope. Known candidate CPU time
must fit the requested wall seconds times the thread count. Known candidate
GPU work must be zero. Missing CPU or GPU time yields
`candidate_compute_time_check: unknown` even if the resource request is accepted.
Known times within bounds provide a necessary planning check. Cost,
memory use and task quality each require separate evidence.

The comparison records caller estimates only. [The routing decision](model-card.md#which-baseline-to-beat)
still depends on a real incumbent, consented feedback, measured misroute
costs and a fallback the operator can use. Check the interface with
`python -m pytest -q tests/test_local_pilot_budget.py tests/test_local_pilot_cli.py tests/test_local_pilot_comparison.py`.

### What if only some first routes are checked?

The optional `paired_errors` field asks whether missing judgments could
change the direction of a simulated comparison. Extend the example above
with invented counts. Keep the common intake window and fix a follow-up
interval in seconds after that window closes. A zero interval excludes late
corrections. Use the same original routing rule and set of acceptable queues
for both first routes on each case.

```python
plan["incumbent"]["misroutes"] = plan["candidate"]["misroutes"] = None
plan["paired_errors"] = dict(
    design="offline_replay", followup_seconds=60,
    both_correct=10, both_wrong=2, incumbent_only_wrong=3, candidate_only_wrong=1,
    unjudged_same_route=2, unresolved=2,
)
run_preflight(["--environment-steps", "20", "--routing-comparison", json.dumps(plan)])
```

Assign every intake to exactly one of the six counts, including cases with
no reply. The planner checks the total against `cases`. It cannot verify
case identity, chronology or judgments from aggregate counts.

- When both outcomes are established, count the first four categories by
  correctness. Two different acceptable queues count as both correct.
  Later fixes never replace first routes. Record manual fallback work in full.
- An identical first route with unknown correctness goes in
  `unjudged_same_route` only under the same definition of correctness.
  It contributes zero to the difference even if both were wrong.
- Put everything else in `unresolved`, including missing routes, abstentions
  without a completed first assignment, disputed or missing judgments on
  different routes, and labels arriving after the cutoff. Silence cannot
  establish correctness. Keep both arm misroute totals null if either
  incomplete category is nonzero. Complete counts must agree with any
  supplied totals. Review labels and paired judgments are separate counts.

Read `routing_comparison.paired_errors.candidate_minus_incumbent_misroutes`.
Subtract incumbent-only errors from candidate-only errors, then subtract and
add the unresolved count for the lower and upper limits. Each unresolved case
can change the difference by at most one. Here the range is −4 through 0
errors over **all 20 cases**. Divide both limits by 20 for rate differences.
Only [0, 0] is a definite tie. Any other range containing zero is
indeterminate. These are arithmetic limits on supplied counts. They carry no
statistical confidence, cost ranking or permission to proceed.

### Two possible non-critical designs

Both remain hypothetical. [Discovery](routing-discovery.md) must establish
the incumbent, correction channel and operator burden. Before either design
could proceed, obtain separate approval and an agreement with the data owner
covering permitted fields, access, retention, deletion, withdrawal and
evaluation rights. Training and replay each require their own permission.
Keep real records out of this simulated planning interface.

| Design | Evaluation boundary | Stop and handback |
| --- | --- | --- |
| `offline_replay` | Freeze one historical intake cohort. Compare the recorded incumbent first route with a detached candidate using only information available at intake. Reserve later judgments for scoring at the common cutoff. | Stop on future information, lost provenance or an eligibility breach. Isolate the copy and follow agreed disposal rules. The operator verifies that no queue or routing configuration changed. |
| `silent_shadow` | Predeclare a future intake interval. The incumbent alone routes and handles fallback. An isolated candidate records a proposed first route without showing it to staff or writing to the queue. Freeze both before judging. | Stop on interference, unexpected writes or a breached service limit. Disable the shadow feed. The operator reconciles pending tickets and confirms the ordinary or manual route works before declaring handback. |

For each design agree in advance on a case cap, windows, minimum worthwhile
error reduction, review and latency limits, unacceptable errors and who can
stop the work. Rehearse manual routing first. Stop either design on lost
permission or failed isolation. A strict reduction target requires the upper
bound to clear that target and all agreed safeguards to hold. Leave uncertain
results open. A silent proposal cannot show how staff would act on it or
what labor it would save. Agreements, fallback drills and verified outcomes
remain outstanding under [R8.5](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/27).
