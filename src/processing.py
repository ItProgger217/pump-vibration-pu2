import numpy as np


def to_velocity(voltage, sensitivity, gain):
    # Пересчёт напряжения АЦП в виброскорость, мм/с
    return 1000 * voltage / (sensitivity * gain)


def sliding_mean(x):
    # Центрированное окно из 5 отсчётов, края отражаются без повтора крайней точки
    n = len(x)
    if n < 3:
        raise ValueError("Для отражения нужно хотя бы 3 отсчёта")
    padded = np.pad(x, 2, mode="reflect")
    return np.array([padded[i:i + 5].mean() for i in range(n)])


def amplitude_spectrum(x, fs):
    n = len(x)
    spectrum = np.fft.rfft(x)
    amplitude = np.abs(spectrum) / n
    amplitude[1:] *= 2
    if n % 2 == 0:
        amplitude[-1] /= 2
    freq = np.fft.rfftfreq(n, d=1 / fs)
    return freq, amplitude


def find_f1(freq, amplitude):
    band = (freq >= 15) & (freq <= 27)
    if not band.any():
        raise ValueError("В сетке нет частот 15-27 Гц")
    indexes = np.where(band)[0]
    k1 = indexes[np.argmax(amplitude[indexes])]
    return k1, freq[k1]


def make_masks(freq, k1, fs):
    n = len(freq)
    # Индекс сетки, ближайший к 50 Гц
    k50 = int(np.argmin(np.abs(freq - 50)))
    k2 = 2 * k1

    if k2 == k50:
        raise ValueError("2f1 = 50 Гц: вторую гармонику и наводку одной частотной маской не разделить")

    drift = (freq >= 0) & (freq <= 1)
    first = np.zeros(n, dtype=bool)
    first[k1] = True
    second = np.zeros(n, dtype=bool)
    second[k2] = True
    mains = np.zeros(n, dtype=bool)
    mains[k50] = True
    residual = ~(drift | first | second | mains)

    return {
        "drift": drift,
        "first": first,
        "second": second,
        "mains": mains,
        "residual": residual,
    }, k2, k50


def restore(spectrum, mask, n):
    # Восстановление по коэффициентам: маска True оставляет коэффициент, остальные нули
    return np.fft.irfft(np.where(mask, spectrum, 0), n=n)


def zero_band(spectrum, freq, low, high):
    return np.fft.irfft(np.where((freq >= low) & (freq <= high), 0, spectrum), n=2 * (len(freq) - 1))


def split_components(x, fs):
    freq, amplitude = amplitude_spectrum(x, fs)
    k1, f1 = find_f1(freq, amplitude)
    masks, k2, k50 = make_masks(freq, k1, fs)
    spectrum = np.fft.rfft(x)
    parts = {name: restore(spectrum, mask, len(x)) for name, mask in masks.items()}
    return freq, amplitude, k1, k2, k50, masks, parts


def retention(before, after):
    # Доля сохранившейся амплитуды на одной и той же частоте
    if before < 1e-9:
        return float("nan")
    return after / before
