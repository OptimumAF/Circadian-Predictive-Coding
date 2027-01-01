# Check a delayed classifier window against the requested policy

Use the [standalone verifier](../src/app/window_policy_verification.py)
before accepting a window in a future comparison. A receipt and its copy
can agree even when the runner executed a different period. Keep the
requested `ReferencePolicy` or frozen `FittedController` outside the
receipt, along with the schedule, initial wake credit and the window's
own budget counter.

```python
from src.app.window_policy_verification import WindowPolicyMismatch, verify_window_policy

try:
    charges = verify_window_policy(
        receipt,
        policy=requested_policy,
        packets=2,
        label_delay=3,
        rows_per_packet=8,
        wake_credit=2,
        budget_updates=window_budget.updates_completed,
    )
except WindowPolicyMismatch as failure:
    rejected_charges = failure.charges
    raise
```

Preserve the original receipt and external budget on either path.
On refusal, stop before another window, selection or score. The exception
carries an immutable copy of the available attempted wake, acknowledgement,
diagnostic row and binding-read counts. Missing or invalid counters become
`None`. Reported attempts remain unverified claims on rejection.

This check covers pristine ordinary TRAIN windows from
[AttributionStream](../src/app/coupled_attribution.py) using versions
`a0` and `c0`, the default attribution episode, oldest-ready classifier
feedback and verified correct waits. Supply 1–31 equal-size packets
with at most 4,096 rows total, delay 0–512 ticks and wake credit between
zero and the packet count. Replay and auxiliary arrival observers are
outside this scope.

The verifier reconstructs observations from the FIFO cursor and ready
events, checks the exact policy decision and reason at each tick, and
reconciles applied updates, acknowledgement proofs and pending packets.
A wrong prediction on a wait leaves the packet pending. Agreement cannot
establish the underlying predictions, task outcomes or all-in fit costs.
The checker neither starts a trial nor changes the frozen #776 procedure.

Run the [literal controls](../tests/test_window_policy_verification.py)
with `python -B -m pytest -p no:cacheprovider tests/test_window_policy_verification.py`.
