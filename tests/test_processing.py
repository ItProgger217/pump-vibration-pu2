import numpy as np
import pytest
from scipy.signal import find_peaks

from src.processing import (
    amplitude_spectrum,
    find_f1,
    restore,
    sliding_mean,
    split_components,
    to_velocity,
)


def test_sliding_mean_edges():
    result = sliding_mean(np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    assert result == pytest.approx([2.2, 2.4, 3.0, 3.6, 3.8])


def test_velocity_different_gains():
    assert (to_velocity(-0.48, 4.0, 40), to_velocity(-0.48, 4.0, 50)) == pytest.approx((-3.0, -2.4))


def test_grid_example():
    freq = np.fft.rfftfreq(200, d=1 / 100)
    assert freq[14] == pytest.approx(7.0)


def test_tone_dc_and_amplitude():
    fs, n = 128.0, 256
    t = np.arange(n) / fs
    x = 0.4 + 1.2 * np.sin(2 * np.pi * 8 * t + 0.7)

    freq, amplitude = amplitude_spectrum(x, fs)
    k = int(np.argmin(np.abs(freq - 8)))

    assert (amplitude[0], amplitude[k]) == pytest.approx((0.4, 1.2))


def test_restore_harmonic_keeps_phase():
    fs, n = 128.0, 256
    t = np.arange(n) / fs
    x = 0.4 + 1.2 * np.sin(2 * np.pi * 8 * t + 0.7)

    spectrum = np.fft.rfft(x)
    mask = np.zeros(len(spectrum), dtype=bool)
    mask[16] = True  # 8 Гц при шаге fs/N = 0.5 Гц
    restored = restore(spectrum, mask, n)

    assert np.allclose(restored, 1.2 * np.sin(2 * np.pi * 8 * t + 0.7), atol=1e-12)


def test_nyquist_and_odd_length():
    fs = 8.0
    even = np.array([(-1.0) ** i for i in range(256)])
    _, amplitude = amplitude_spectrum(even, fs)

    odd = np.arange(199, dtype=float)
    spectrum = np.fft.rfft(odd)
    restored = np.fft.irfft(spectrum, n=199)

    assert amplitude[-1] == pytest.approx(1.0) and len(restored) == 199


def test_sum_of_five_components():
    fs, n = 256.0, 1024
    t = np.arange(n) / fs
    rng = np.random.default_rng(0)
    x = (0.5 + 0.1 * t + 2.0 * np.sin(2 * np.pi * 16 * t + 0.3)
         + 1.0 * np.sin(2 * np.pi * 32 * t + 1.1)
         + 1.5 * np.sin(2 * np.pi * 50 * t)
         + 0.05 * rng.standard_normal(n))

    _, _, _, _, _, _, parts = split_components(x, fs)
    total = sum(parts.values())

    assert np.max(np.abs(x - total)) <= 1e-10


def test_second_harmonic_equals_mains_raises():
    fs, n = 256.0, 1024
    t = np.arange(n) / fs
    x = np.sin(2 * np.pi * 25 * t) + np.sin(2 * np.pi * 50 * t)

    with pytest.raises(ValueError):
        split_components(x, fs)


def test_find_peaks_distance():
    fs, n = 256.0, 1024
    t = np.arange(n) / fs
    x = 2.0 * np.sin(2 * np.pi * 49.5 * t) + 2.0 * np.sin(2 * np.pi * 50.0 * t)
    _, amplitude = amplitude_spectrum(x, fs)

    near = find_peaks(amplitude, prominence=0.5, distance=1)
    far = find_peaks(amplitude, prominence=0.5, distance=4)

    assert (len(near[0]), len(far[0])) == (2, 1)
