# Account for one 50-command prediction

Use [reconcile_fifo](../src/core/action_fifo.py) to check an invented sequence
of queue events. Keep the prediction intact. Splitting 50 commands into
shorter requests would charge extra model calls.

## Seven steps with 43 commands pending

```python
from src.core.action_fifo import FifoEvent, reconcile_fifo

events = (FifoEvent("predicted", "example"),) + tuple(
    FifoEvent(kind, "example", index)
    for index in range(7)
    for kind in ("popped", "attempted", "returned")
)
receipt = reconcile_fifo(events)
```

This prefix records one model call, 50 generated commands, seven pops,
seven step attempts and seven normal returns. Its status is `pending`.
The 43 unused commands are still queued. A return records completion of
the call. It says nothing about task success. Check the receipt with
`generated == popped + pending + discarded` and
`attempted == returned + failed_steps`.

## Read the next event

Pass an immutable tuple of 1–151 events in order. Use one prediction ID
throughout, with 1–64 printable ASCII characters and no leading or trailing
spaces. Start with `predicted` or `prediction_failed` without an index.
Either charges one call. A failed prediction generates zero commands and
closes the record.

Use consecutive integer indices 0–49. Each `popped` entry needs an
`attempted` step and its outcome at the same index. End a prefix only
between complete entries. For the example above, these are alternative
continuations.

| Events after the prefix | Popped | Attempted | Returned | Pending | Discarded |
| --- | ---: | ---: | ---: | ---: | ---: |
| `refused` at 7 | 7 | 7 | 7 | 0 | 43 |
| `popped`, `attempted`, `step_failed` at 7 | 8 | 8 | 7 | 0 | 42 |
| `popped`, `attempted`, `terminated` or `truncated` at 7 | 8 | 8 | 8 | 0 | 42 |
| `reset` without an index | 7 | 7 | 7 | 0 | 43 |

A refusal counts the declined command in the discarded tail. A failed
step has already consumed its command. Each row closes the record with
the corresponding outcome. Fifty ordinary returns close it as `exhausted`.
The verifier raises `ValueError` for malformed traces, including retries
after failure or extra work after closure.

## Limits

These counts describe supplied events only. They cannot authenticate
collection or verify action values, policy versions, noise or resets.
The [source review](reports/smolvla-source-review.md#count-predictions-separately-from-physical-steps)
covers the single-command queue and direct prediction distinction.
The camera and controller mapping, runtime compatibility and permission
gates remain open. R6.5 and G6 still require separate evidence.
