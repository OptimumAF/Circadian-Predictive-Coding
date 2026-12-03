"""Deterministic public pixels and labels for recurring or stationary streams.

``make_sensor_stream()`` returns twelve owned batches of 4x4 flattened
float64 frames and binary column targets. Four baseline batches precede four
brightness-shifted batches and four exact baseline returns. In the gradual
condition the middle four offsets increase in equal steps. An optional camera
negative inverts only the middle phase. The low-data version reduces the
inverted batches from four frames to one. The three-context stream visits both
shifts before returning to baseline. The stationary control uses twelve
exact baseline batches, with optional fixed stationary pixel noise. Pixels contain no context IDs. This module does not
release labels, run a learner, calibrate a
detector, select a probe, or define comparative scientific acceptance criteria.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


GRADUAL_BRIGHTNESS_OFFSETS = (0.0,) * 4 + (0.0625, 0.125, 0.1875, 0.25) + (0.0,) * 4
LOW_DATA_INVERSION_LABELS = (0, 1, 0, 1)
LOW_DATA_INVERSION_BATCH_ROWS = (4,) * 4 + (1,) * 4 + (4,) * 4
STATIONARY_NOISE_SEED = 83971
STATIONARY_NOISE_RANGE = (-0.025, 0.025)
THREE_CONTEXT_SENSOR_PHASES = ("A", "brightness_plus_0.25", "contrast_inversion", "A_return")


@dataclass(frozen=True)
class SensorBatch:
    """A fixture's public flattened frames and their separate binary targets."""

    features: NDArray[np.float64]
    targets: NDArray[np.float64]


def make_sensor_stream(
    *,
    stationary: bool = False,
    stationary_noise: bool = False,
    contrast_inversion: bool = False,
    gradual_brightness: bool = False,
    low_data_inversion: bool = False,
    three_context: bool = False,
) -> tuple[SensorBatch, ...]:
    """Build a fixed, balanced, label-preserving A-to-B-to-A stream.

    A class-zero frame has a brighter left half; class one reverses the halves.
    Why: adding the same brightness to all pixels changes the sensor condition
    while preserving the underlying left-versus-right classification rule.
    With stationary=True, all twelve batches use baseline A. With stationary_noise=True,
    a local generator independently perturbs each pixel without changing its label.
    With contrast_inversion=True, B uses a camera negative (1 - pixels), keeping
    object-identity labels. The contrast rule therefore reverses in that phase.
    With gradual_brightness=True, B adds 1/16, 2/16, 3/16 and 4/16 in order.
    With low_data_inversion=True, B delivers one inverted frame per batch.
    With three_context=True, brightness and inversion are separate full phases.
    Every returned array is independent, including repeated contexts and calls.
    """
    if type(stationary) is not bool:
        raise ValueError("stationary must be an exact boolean")
    if type(stationary_noise) is not bool or (stationary_noise and not stationary):
        raise ValueError("stationary noise must be an exact bool and requires stationary A")
    if type(contrast_inversion) is not bool:
        raise ValueError("contrast_inversion must be an exact boolean")
    if type(gradual_brightness) is not bool:
        raise ValueError("gradual_brightness must be an exact boolean")
    if type(low_data_inversion) is not bool:
        raise ValueError("low_data_inversion must be an exact boolean")
    if type(three_context) is not bool:
        raise ValueError("three_context must be an exact boolean")
    if stationary and contrast_inversion:
        raise ValueError("stationary and contrast_inversion cannot both be enabled")
    if gradual_brightness and (stationary or contrast_inversion):
        raise ValueError("gradual brightness requires its own sensor condition")
    if low_data_inversion and (stationary or contrast_inversion or gradual_brightness):
        raise ValueError("low-data inversion requires its own sensor condition")
    if three_context and (
        stationary or contrast_inversion or gradual_brightness or low_data_inversion
    ):
        raise ValueError("three-context requires its own sensor condition")
    targets = np.array([[0.0], [1.0], [0.0], [1.0]], dtype=np.float64)
    frames: NDArray[np.float64] = np.full((4, 4, 4), 0.1, dtype=np.float64)
    frames[0::2, :, :2] = 0.6
    frames[1::2, :, 2:] = 0.6
    baseline = frames.reshape(4, 16)
    if stationary_noise:
        rng = np.random.default_rng(STATIONARY_NOISE_SEED)
        return tuple(
            SensorBatch(
                baseline + rng.uniform(*STATIONARY_NOISE_RANGE, size=baseline.shape),
                targets.copy(),
            )
            for _ in range(12)
        )
    if three_context:
        phases = (baseline, np.clip(baseline + 0.25, 0.0, 1.0), 1.0 - baseline, baseline)
        return tuple(
            SensorBatch(features.copy(), targets.copy()) for features in phases for _ in range(4)
        )
    if low_data_inversion:
        before = tuple(SensorBatch(baseline.copy(), targets.copy()) for _ in range(4))
        shifted = tuple(
            SensorBatch(1.0 - baseline[row : row + 1], targets[row : row + 1].copy())
            for row in LOW_DATA_INVERSION_LABELS
        )
        returned = tuple(SensorBatch(baseline.copy(), targets.copy()) for _ in range(4))
        return before + shifted + returned
    if contrast_inversion:
        return tuple(
            SensorBatch(
                features=(1.0 - baseline).copy() if 4 <= tick < 8 else baseline.copy(),
                targets=targets.copy(),
            )
            for tick in range(12)
        )
    # No clipping: even the shifted high level (0.85) remains a valid pixel.
    if stationary:
        brightness_offsets = (0.0,) * 12
    elif gradual_brightness:
        brightness_offsets = GRADUAL_BRIGHTNESS_OFFSETS
    else:
        brightness_offsets = (0.0,) * 4 + (0.25,) * 4 + (0.0,) * 4
    return tuple(
        SensorBatch(features=(baseline + offset).copy(), targets=targets.copy())
        for offset in brightness_offsets
    )
