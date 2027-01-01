# Check retention against the original pause

Use [`require_current_paused_retention`](../src/adapters/paused_retention_check.py)
when the trusted supervisor still owns the original paused installation.
A matching [retained gate](retained-paused-gate.md) can coexist with an
opt-out or an expired declaration. This optional check refuses both.
It returns `None` on a match and creates no permission or reusable receipt.

## Keep independent inputs

Before the call, isolate the live installation from serving, updates,
deferrals and owner changes. Keep it isolated through the decision.
Retain the original owner, lifecycle, shared wrapper, gate and exact
resource callback object. Retain the original sharing and managed record
policies, the [same-lease capture](managed-sharing-observation.md), the
authority digest and the [bound manifest](paused-composite-manifest.md)
independently of any proposed bytes.

```python
from src.adapters.paused_retention_check import require_current_paused_retention

require_current_paused_retention(
    owner, lifecycle=lifecycle, shared=shared, gate=gate,
    resource_available=original_probe, policy=declared_limits,
    record_policy=record_policy, original=original, manifest=manifest,
    authority_sha256=authority_sha256, limits=pair_limits,
    tick=tick, seconds=seconds,
)
```

Supply the original `CodecLimits` for the **remaining pair capacity** after
deducting graph bytes. Keep the aggregate record policy intact.
One fresh [capture](../src/app/managed_sharing_observation.py) takes the
gate and records under the same leases. Reusing `original` as that answer
fails. After lease release the [pair codec](managed-paused-checkpoint-codec.md)
checks the retained references and metadata, including paid work and
deferrals. The manifest supplies the source and policy binding and the
`payload_sha256` capture identifier. The complete pair must match
`lifecycle_sha256`. The separately encoded gate must match `sharing_sha256`.

## Supply time from the original authority

- Pass a plain integer `tick` in `[0, 2**63)` at least as recent as both
  `last_tick` and `inbox_last_tick`. Each declaration expires at its original
  tick plus `max_retention_ticks`. With anchor 2, last tick 4 and cap 5,
  tick 6 is inside that window. Tick 7 already fails.
- Pass `seconds=None` with elapsed retention disabled. Otherwise supply a
  finite nonnegative Python `float` on the original elapsed clock, at least
  `last_seconds`. The sample must fall strictly below each declaration’s
  original seconds plus `max_retention_seconds`. Apply that same cap to
  `auxiliary_started_at` when present. An anchor of 2.0 and a cap of 5.0
  reject 7.0 even at tick 6. A nonfinite deadline also fails.

The [retention rules](../src/core/paused_retention.py) apply even if the
metadata matches perfectly. A stopped owner or inbox, retired owner, unready
payload, installed driver, lifecycle failure, retention fault, revoked key
or opted-out subject blocks the check. Keep the state isolated on refusal.

## Account for the check

Before entry, charge the fresh observation and one full pair encoding
allowance. The gate and each recorded deferral reason consume one aggregate
record apiece. The 120-byte header and 144-byte gate both count against the
pair ceiling. Budget another 144 bytes for the separate gate encoding.
Include intermediate gate comparisons, copies, hashing, retained references,
RSS and elapsed work separately. The caller keeps the ledger and preserves
failed charges. The check cannot debit the coordinator for you.

The caller must establish current consent, trusted clock continuity and
freshness through any later action. The check reads no clock and advances
no watermark. A sample can move backwards relative to an earlier call yet
still clear the stored floor. A withdrawal after capture can also escape
observation. Metadata agreement cannot establish payload identity or detect
joint replacement of the original and its pins. Keep preparation and
installation separate. This check grants no cleanup, retry, consent renewal,
restoration, activation or publication.
