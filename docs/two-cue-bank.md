# Both cues in a synthetic rehearsal bank

[Issue #944](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/944)
covers software composition under R4.2. The opt-in
[run_bank helper](../scripts/two_cue_bank.py) has no CLI or default callbacks.
It uses the existing episode codec, recent FIFO and
[recurrent joint policy](../src/app/context_joint_rehearsal.py).
All frame coordinates and action sequences are invented internally.
There is no environment, model, numerical fitting, delayed-label clock,
candidate publication, or test split. Nothing here changes the sequential
example, revisits #383 or grants another run.

Supply explicit consent, a fresh Ledger and two trusted inert scripts.
For each TRAIN arrival, fit receives the kind and a tuple of whole episodes.
It must return None. A wake precedes any joint call. The bank selects only
earlier arrivals and admits the current record after both calls succeed.
Blue arrives before red within each pair. The returning A has new IDs but
repeats A content. The policy orders retained matches newest first.

| Checkpoint | Current | Joint order for each cue | Check roster for both cues |
| --- | --- | --- | --- |
| 2 | A | none | A |
| 4 | B | B, A | A, B |
| 6 | C | C, B, A | A, B, C |
| 8 | A | A, C, B | A, B, C |

One check call receives the point and the whole ordered roster of
(context, cue) keys. Its exact tuple of booleans follows that order.
The script is responsible for positional correspondence. Each cue qualifies
only when every other arrived context succeeded on that cue at introduction.
With no prior context or a missed prerequisite, simultaneous is unknown
(None) for that cue. Otherwise current and all old responses must succeed
**at this checkpoint**. Both requires two qualifying cues and is unknown if
either is unknown. Returning A is current, so only B and C qualify as old.
A return success alone establishes neither continuous retention nor recovery.
Answers never steer selection.

The complete path requests eight wakes (72 rows), six joint fits
(2 x 18 + 4 x 27 = 144 rows), 24 separate nine-row reset units and four
checks (2 + 4 + 6 + 6 = 18 answers). Reset units count episode boundaries
offered to a script. No hidden state is computed. Eight encoded entries
cost at most 8 x (2790 + 1) x 8 = 178624 retained array bytes, excluding
temporary copies, Python objects and process overhead. The caller's ledger
charges requests before dispatch, including failed calls. Bad returns or
exceptions stop the composition with no retry or partial checkpoint report.
These are software checks only. Any execution needs separate authorization.
