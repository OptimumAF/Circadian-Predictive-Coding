# Proposed clocks and costs for a longer simulated service window

[The schedule](../scripts/long_feedback_schedule.py) declares offsets for one
arm. Importing it constructs immutable metadata only. Call
`validate_schedule(SCHEDULE)` to check the declaration and return its per-arm
costs. It has no runner, model, data, grant or clock. The [short pilot](scheduled-feedback.md)
and its recorded evidence retain their original settings.

## One common origin

Choose one reader origin per arm. Add it exactly once to each offset.
`slot_ns(i)` takes a zero-based global index. Each of eight chunks has 4,000
slots spaced 9,975,000 ns apart. Chunk starts are 39.9 s apart regardless of
lateness. Never rebase a chunk to completion of the preceding one. The last
slot is due at +319.190025 s. Its 40 ms response budget ends at +319.230025 s.
Keep late, unfinished and unattempted slots in the ledger.

`writer_ns(tick)` adds 80 ms to 25 ms times the logical tick. For one-based
packet i, observe and wait at tick 24(i−1), then record the label and request
one wake after 2, 4 or 6 ticks cyclically. All label ticks are even. Only
a verified first `serving_active` deferral permits one more opportunity at
the original label tick plus four. The caller owns one-use enforcement.
Stop on any other refusal, a second deferral or a failed or uncertain return.
A late event keeps its original due time. The last label is due at +306.78 s
and its conditional opportunity at +306.88 s.

Guard after each eighth completed update. Preserve refusals and discard
early accepts. Only the accepted packet 512 guard can authorize publication,
which must finish by +311 s. Allow rollback of that publication at +314 s.
A final rejection earns neither operation. Retain the tail to +320 s, stop
the reader at +324 s and require a joined reader by +326 s. These offsets
cannot enforce a process timeout or establish successful service.

## Maximum work

| Work | One arm | Two arms |
| --- | ---: | ---: |
| Scheduled four-row reads | 32,000 | 64,000 |
| Ordinary decisions | 1,024 | 2,048 |
| Conditional extra decisions | 512 | 1,024 |
| Total decisions | 1,536 | 3,072 |
| TRAIN updates | 512 | 1,024 |
| TRAIN rows | 2,097,152 | 4,194,304 |
| Guards | 64 | 128 |
| Two-row guard calls | 256 | 512 |
| Four-row fingerprints | 2 | 4 |
| Eight-row detached endpoint calls | 4 | 8 |
| Prediction calls | 32,262 | 64,524 |
| Prediction rows | 128,552 | 257,104 |
| Publications and rollbacks | 1 each | 2 each |

Each TRAIN packet repeats the four-row axis template 1,024 times.
The clean arm has no inversions. In the adverse arm invert both new labels
on packets 17–48, 145–176, 273–304 and 401–432 inclusive. These 128 packets
account for 262,144 inverted rows. Of 46 multiples of eleven, 12 fall inside
the bursts and receive no additional corruption. The other 34 invert the old
negative only, for 34,816 rows. All 296,960 inversions are already charged
within the TRAIN total. Repetitions supply no independent examples.

Two float64 features and one float64 target occupy 98,304 logical bytes per
packet, 48 MiB for one full retained arm and 96 MiB cumulatively across two.
The inbox retains applied inputs until explicit erasure. Do not multiply
the one-packet estimate by just the number of pending packets. These counts
exclude copies, Python objects, model state, guard forks, telemetry and
encoding. RSS, storage, wall limits and monitoring need independent review
before execution. [Arithmetic tests](../tests/test_long_feedback_schedule.py)
cover the planned clocks and costs only.
