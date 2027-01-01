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
identifiers, names and operational records. The four top-level fields are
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
| `label_events`, `labeled_cases` | Count human routing labels, including revisions, then distinct tickets with at least one label. Replaying a stored label adds no new label event. |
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
