"""Feature extraction shared by hardware-session training and live inference."""
import math
import statistics

FEATURES = (
    'vibration_rms_g', 'vibration_peak_g', 'accel_crest_factor',
    'current_mean_ma', 'current_sd_ma', 'voltage_mean_v', 'rpm_mean',
)
WINDOW_SAMPLES = 250  # about 5 seconds for the current 50 Hz firmware


def extract_window_features(rows):
    if len(rows) != WINDOW_SAMPLES:
        raise ValueError(f'Exactly {WINDOW_SAMPLES} rows are required per window')
    axes = [[float(row[key]) for row in rows] for key in ('ax_g', 'ay_g', 'az_g')]
    means = [statistics.fmean(axis) for axis in axes]
    dynamic = [
        math.sqrt(sum((axes[axis][i] - means[axis]) ** 2 for axis in range(3)))
        for i in range(WINDOW_SAMPLES)
    ]
    rms = math.sqrt(statistics.fmean(value * value for value in dynamic))
    peak = max(dynamic)
    currents = [float(row['current_ma']) for row in rows]
    voltages = [float(row['voltage_v']) for row in rows]
    rpms = [float(row['rpm']) for row in rows]
    values = {
        'vibration_rms_g': rms,
        'vibration_peak_g': peak,
        'accel_crest_factor': peak / rms if rms > 1e-12 else 0.0,
        'current_mean_ma': statistics.fmean(currents),
        'current_sd_ma': statistics.pstdev(currents),
        'voltage_mean_v': statistics.fmean(voltages),
        'rpm_mean': statistics.fmean(rpms),
    }
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError('Window features must be finite')
    return values
