# Frozen V-JEPA 2 on synthetic motion and line navigation

**Retain the cache check and the same-state action diagnostic. Stop expanding
the pooled motion classifier and the action-specific mean residual on this
evidence.** The classifier lost to a simple visual cue. The residual captured
part of the effect of the action but lost its small one-step advantage over a
recursive rollout.

This [R6.8 report](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/821)
covers the frozen ViT-L encoder at revision
`b3c1679b7c34d3255ef3547f27c7b226aefab26f`. The
[feature guide](../vjepa2-local-features.md) describes preprocessing, pooling,
cache identity and splits. The [coordinate controls](line-navigation-world-models.md)
use a different representation. Their actuator, replay and actor work is
accounted for separately.

## What the comparisons support

- **Feature identity.** The repeated A clip matched bit for bit and B differed.
  Reading the saved report returned the same three A/B/A vectors and provenance
  with zero encoder calls. Keep this as a check that reuse preserves the inputs
  to a downstream comparison. This repeat measured determinism on one host.
- **Motion direction.** On four clips from two new scenes, frozen features
  scored 3/4 with mean cross-entropy 0.464601. Signed RGB displacement scored
  4/4 at 0.277267. The RGB rule knows which marker to track. Retain this cheap
  control for this fixture. The comparison supplies no evidence of a predictive
  advantage for the more expensive representation here.
- **Visual prediction.** On two development trajectories, conditioning on
  action lowered one-step L2 from 0.144489 to 0.142018 and raised mean recursive
  L2 from 0.215423 to 0.217825. The [frozen rule](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/530#issuecomment-7393395109)
  required both errors to fall. At a common start, the blind predictor gave
  identical outputs for opposite actions. The conditioned predictor separated
  them by 0.057796 against 0.126829 observed, with cosine alignment 0.660049.
  Keep this paired check because it distinguishes ignoring the action from
  underestimating its effect even when aggregate errors are close.
- **State-dependent residuals.** The launcher omitted the isolated
  dependency path. All four cached TRAIN fits completed before the offline
  import failed.
  The [dependency check](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/552#issuecomment-7395351032)
  later resolved the entry points. The sole attempt remains spent. The fresh
  comparison has no score and requires renewed explicit authorization.

## Observed cost across five invocations

Each issue link points to the published result. Times include the enclosing
host process. The download is separate. Loads count returned native models.
Frames count four per encoder call, including repeated inputs.

| Receipt | Host seconds | Loads | Forwards | Frames | Fits | Sampled peak RSS (bytes) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [#526 qualification](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/526#issuecomment-7393003803) | 15.760 | 1 | 3 | 12 | 0 | 1,615,159,296 |
| [#528 motion](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/528#issuecomment-7393216154) | 47.880 | 1 | 12 | 48 | 2 | 1,626,550,272 |
| [#530 dynamics](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/530#issuecomment-7393450214) | 58.372 | 1 | 18 | 72 | 2 | 1,625,366,528 |
| [#544 readback](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/544#issuecomment-7394533423) | 0.202 | 0 | 0 | 0 | 0 | unreported |
| [#552 interrupted](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/552#issuecomment-7395351032) | 4.280 | 0 | 0 | 0 | 4 | 220,340,224 |
| **Total** | **126.494** | **3** | **33** | **132** | **8** | **1,626,550,272 max observed** |

The one-time 1,303,947,864-byte download took 71.900 seconds. Including it
brings recorded time to **198.394 seconds**. The three completed encoder runs
used 122.012 host seconds including 7.621 for asset checks and 9.696 for
loading. The 5.248 ms readback lookup falls inside the 0.202 seconds for
#544. Similarly, the 3.833-second failed body falls inside #552's host time.
Other setup, software checks and storage overhead have no time allocation here.
The sampled peaks describe individual processes and omit #544.

The fits consumed **88 TRAIN row exposures**. Motion used two fits on eight
clips each and scored eight development rows across the two arms. Dynamics
used two fits on twelve transitions each, with 16 simulator instances, 20
steps, 24 cache hits and 28 forecasts. The last four fits each reused the
same twelve transitions via ten cached TRAIN observations. The failed attempt
added zero simulation steps and forecasts. The counts include repeated work
on shared rows. All native encoding used frozen weights.

The [integration record](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/18#issuecomment-7397528572)
covers the software and the original failure. Raw evidence remains local.
This decision rests on published development receipts. Native-objective
transfer, learned control and the [G6 exit](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/25)
remain open.
