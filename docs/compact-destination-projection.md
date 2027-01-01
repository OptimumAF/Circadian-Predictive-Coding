# Reduce a sparse graph by destination range

[CompactDestinationProjection](../src/core/compact_destination_projection.py)
is an opt-in function of one supplied vector. Use it to check the projection
alone. For synchronous ticks, the [partition runner](partitioned-recurrence.md#choose-the-projection-layout)
accepts `backend="compact"` and owns the drive, activation and checkpoint
boundary. The default stays `"full"`. The
[restart comparison](partition-restart-measurement.md) retains the
full-width work in its published costs.

The [checkpoint handoff between layouts](compact-handoff.md) failed during
the first partition setup, before any partition tick or frame transfer.
The allowance is spent. Continuity and relative speed remain unverified.

Instantiate `CompactDestinationProjection(width, sources, destinations, weights,
owners=3)` and call `project(state)`. Keep inputs quiescent during the call.
Construction delegates global edge admission to the existing
[sparse reference](../src/core/sparse_recurrence.py). Its temporary graph copy,
the stable sort and the destination cuts are setup work. The plan owns the
three edge arrays it keeps. Sources still name positions in the entire input.

## Why reduce locally?

The public runner asks every owner for a full projection and reads a slice
afterward. For a width N and P owners, that produces PN reducer output slots
per call. An owner with no links also allocates that full zero vector.

Here owner i covers the half-open interval from floor(iN/P) to
floor((i+1)N/P). A stable destination sort preserves each destination's
original incoming order. Changing that order can change a sum in float64.
Subtracting the first destination in each interval gives local indexes
between zero and its length minus one. Each occupied range therefore asks
for exactly its own length from `bincount`. An empty range leaves the
corresponding output positions at zero. This permits one old-state validation
for the entire call. If products or sums overflow, the private result is
discarded and the original state remains available.

For example, with seven units and three owners the widths are 2, 2 and 3.
If the only destinations are 0, 4 and 6, the middle range needs no reduction.
The reducers return 2 + 3 = 5 float64 positions. The complete result still
has seven positions.

| Logical payload per projection | Full-width owners | Compact owners |
| --- | ---: | ---: |
| Retained source, destination and weight arrays for E edges | 24E bytes | 24E bytes |
| Assembled destination vector | 8N bytes | 8N bytes |
| Aggregate reducer output bytes across sequential calls | 8PN | At most 8N |
| Maximum one reducer's output bytes | 8N | At most 8 × ceil(N/P) |

Skipping an owner with no incoming links can lower the last two counts.
The table covers selected arrays. It excludes region descriptors, setup
scratch, gathered values, edge products, validation buffers, allocator costs
and any state history. Outputs across owners need not coexist. These bounds
alone establish neither a process peak nor a speed improvement. No transport
or parallel execution is involved.

## Verification boundary

The [literal controls](../tests/test_compact_destination_projection.py) use
widths three and seven. They compare against explicit expected bytes and a
serial projection, check actual local reducer widths, and exercise malformed
edges, unused invalid inputs and an overflow in the last occupied range.
A later valid request supplies independent inputs. The focused software path
is `tests/test_compact_destination_projection.py`.

This [R9.7 increment](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/895)
keeps the current unit and edge limits. Any future comparison needs separate
prospective admission and a control for setup, trace copies and state checks.
The original measured cases and [R9 task and scaling requirements](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/28)
remain separate.
