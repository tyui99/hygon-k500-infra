"""Diagnostic 16 kHz mono frontend. Process 20 ms frames with 10 ms hop."""
import numpy as np
from scipy.signal import butter, sosfilt


def enhance(x):
    y = sosfilt(butter(2, 95, 'highpass', fs=16000, output='sos'), x)
    y = np.pad(y, (160, 320))
    out = np.zeros_like(y)
    win = np.sqrt(np.hanning(321)[:-1])
    noise = None
    gain = 1.
    for i in range(0, len(y) - 319, 160):
        frame = y[i:i + 320]
        spectrum = np.fft.rfft(frame * win)
        power = abs(spectrum) ** 2
        if noise is None:
            noise = power.copy()
        ratio = power.sum() / max(1e-9, noise.sum())
        alpha = .06 if ratio < 2 else .001
        noise += alpha * (power - noise)
        mask = np.maximum(.08, 1 - 1.6 * noise / (power + 1e-10))
        level = np.sqrt(np.mean(frame ** 2))
        target = np.clip(.04 / max(level, 1e-6), 1, 6) if ratio > 3 else 1.
        gain += (.65 if target > gain or level > .04 else .12) * (target - gain)
        out[i:i + 320] += np.fft.irfft(spectrum * mask) * win * gain
    return np.clip(out[160:160 + len(x)], -.99, .99)
