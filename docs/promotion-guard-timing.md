# Promotion guard timing

The [guard policy](promotion-guards.md) compares the larger of two candidate
prediction times against its latency limit. Each interval in seconds covers
prediction and copying its output for the new or old batch. Input copying,
checks and scoring fall outside those intervals. The demo uses
`perf_counter` for this policy clock.

To observe the inclusive cost of one guard evaluation in Python, pass a fresh
observation to the single-update rejection demo or to the
`PromotionGuardEvaluator` constructor. Read it after the call finishes.

```python
from src.adapters.promotion_rejection_demo import run_rejection_demo
from src.app.promotion_guard_evaluation import GuardEvaluationObservation

observation = GuardEvaluationObservation()
report = run_rejection_demo(observation=observation)
print(observation.outcome, observation.elapsed_ns)
```

The first observed `evaluate` call samples `perf_counter_ns` before metadata
validation and on return or exception. It includes the executed snapshot copies,
digests, model preparation, resource probe, predictions, checks, scoring,
decision and report construction. Controller admission, ticket work, training
and serving outside the evaluator fall outside this interval.

| Outcome | Meaning |
| --- | --- |
| `absent` | No evaluation has finished on this fresh observation. |
| `returned` | The evaluator returned a report, including a policy refusal. |
| `raised` | The evaluator raised. The caller receives the original exception. |

Zero nanoseconds is a valid reading. Ordinary clock failures, ticks outside
the exact integer range 0 through 2⁶³ − 1 and backward time yield `None`.
The interval includes nested policy work and local timing overhead. Scheduling
can affect it. Adding it to the policy time would double count work.

Reuse preserves the first observation. It stores only scalar status and duration
after completion. The controller still checks the exact evaluator and identical
builder. The optional observation stays outside the policy and JSON report.

Use the ordinary evaluator for managed checkpoint capture. Its schema requires
the eight original ports. An evaluator with a timing observation carries an
extra reference, so managed capture refuses it even after the interval ends.
