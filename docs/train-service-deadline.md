# An optional service deadline for a simulated TRAIN queue

A policy that keeps waiting on an incorrect first packet can repeatedly see
the same error. The [original comparison](controller-shift.md#one-frozen-comparison-with-eight-shifts)
remains unchanged. This [standalone control](../src/core/train_service_deadline.py)
lets a simulator distinguish the policy's choice from a service rule.

## One opportunity

Have the queue owner supply fresh ordinary TRAIN feedback for the oldest
ready packet, or no feedback for an empty queue. Use the original chooser
once. To opt in, pass its decision and the same observation to the rule.

```python
from src.core.train_service_deadline import service_deadline

decision = service_deadline(
    observation, original, training_allowed=permitted, credit_expires_at=end_tick
)
```

The first tick at which credit is invalid is `end_tick`. An empty queue,
missing training permission, expired credit or exhausted wake budget blocks
even a requested wake. Otherwise the rule preserves an ordinary `wake1`.
It overrides `wait` only when the current head has mistakes and its label
arrived at least one logical tick ago. Time spent behind another packet counts.
The returned decision retains the original action and reason. The override
flag identifies only a deadline request. Permission and credit remain separate.

After selection, call `decision.simulate()` for a wait. For a wake supply one
scripted outcome, such as `decision.simulate("serving_active")`. Count the
opportunity and head read even on a deferral. A deferral records its reason,
charges no wake and leaves the head pending. `applied` charges one wake and
all packet rows. `return_unknown` charges the same attempted work with unknown
completion. Stop on uncertainty. There is no automatic retry.

The simulator owns FIFO identity, consent, clock, budget, receipts and
one-call discipline. These pure functions neither verify external authority
nor mutate the queue. Advance only on confirmed application or a separately
verified clean acknowledgement. Never acknowledge an error to clear a stall.
The [invented queues](../tests/test_train_service_deadline.py) exercise this
interface without training.

## What a fair comparison would require

Use independent inputs and a prospective schedule with one label arrival
every two consecutive decision ticks and two slots even for the last packet.
Give every arm the same horizon, arrival and permission clocks, credits,
feedback and proof rules. Keep unguarded controls, compare equally guarded
learned and tuned reference policies, and include the deadline alone over
an always-wait policy. Charge fitting, selection, reads, overrides, attempts
and verification. Report pending work and blocked decisions without an extra
drain. There is no service guarantee under overload, denied admission or
insufficient credit, and no evidence of utility from these fixtures.
