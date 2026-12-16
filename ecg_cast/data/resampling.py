"""Exact crop-first resampy Kaiser resampling for native 500 Hz ECG windows."""
import numpy as np
from numba import njit
from resampy.filters import get_filter


def _filter_taps():
    half_filter, precision, _ = get_filter("kaiser_best")
    scaled_filter = 0.5 * half_filter
    step = precision // 2
    # Output sample t is centered at native sample 2*t. Resampy interpolates
    # at table offset zero for the left wing and at one step for the right.
    left_count = len(scaled_filter) // step
    right_count = (len(scaled_filter) - step) // step
    left = scaled_filter[:left_count * step:step].copy()
    right = scaled_filter[step:(right_count + 1) * step:step].copy()
    return left, right


_LEFT, _RIGHT = _filter_taps()


@njit(nogil=True)
def _apply_taps(native, left, right):
    result = np.zeros((len(native), 625, 12), dtype=np.float32)
    for record in range(len(native)):
        for time in range(625):
            center = 2 * time
            # Retain the reference tap order and round to float32 after each
            # update. The float64 coefficients match resampy's product type.
            for tap in range(min(center + 1, len(left))):
                for channel in range(12):
                    result[record, time, channel] += (
                        left[tap] * native[record, center - tap, channel]
                    )
            for tap in range(min(1250 - center - 1, len(right))):
                for channel in range(12):
                    result[record, time, channel] += (
                        right[tap] * native[record, center + tap + 1, channel]
                    )
    return result


def resample_batch_250(native):
    """Convert (batch, 1250, 12) float32 crops to contiguous (batch, 12, 625)."""
    if native.ndim != 3 or native.shape[1:] != (1250, 12) or native.dtype != np.float32:
        raise ValueError("Expected float32 native ECG crops of shape (batch, 1250, 12)")
    output = _apply_taps(np.ascontiguousarray(native), _LEFT, _RIGHT)
    if not np.isfinite(output).all():
        raise ValueError("Resampled ECG contains nonfinite values")
    return np.ascontiguousarray(output.transpose(0, 2, 1))
