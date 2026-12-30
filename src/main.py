import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from src.prepare import prepare
from src.processing import (
    amplitude_spectrum,
    retention,
    sliding_mean,
    split_components,
    zero_band,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
THRESHOLD = 1.30


def rmse(y, s):
    return float(np.sqrt(np.mean((y - s) ** 2)))


def decision(mean, sem):
    low, high = mean - 2 * sem, mean + 2 * sem
    if low > THRESHOLD:
        return "рекомендована проверка центровки"
    if high < THRESHOLD:
        return "превышение порога не обнаружено"
    return "нужны дополнительные прогоны"


def sem(values):
    values = np.asarray(values, dtype=float)
    return values.std(ddof=1) / np.sqrt(len(values))


def analyze():
    signals = pd.read_csv(DATA / "signals.csv", dtype=str, keep_default_na=False)
    runs = pd.read_csv(DATA / "runs.csv")
    reference = pd.read_csv(DATA / "reference.csv")

    clean, log, defects = prepare(signals, runs)
    clean.to_csv(ROOT / "prepared.csv", index=False)
    log.to_csv(ROOT / "cleaning.csv", index=False)
    defects.to_csv(ROOT / "defects.csv", index=False)

    metric_rows = []
    component_frames = []
    series = {}

    for i, run_id in enumerate(runs["run_id"]):
        g = clean[clean["run_id"] == run_id].sort_values("sample")
        x = g["velocity_mm_s"].to_numpy()
        fs = float(runs.loc[i, "fs_hz"])
        n = len(x)

        freq, amplitude, k1, k2, k50, masks, parts = split_components(x, fs)
        mean5 = sliding_mean(x)
        spectrum = np.fft.rfft(x)
        notch = zero_band(spectrum, freq, 50, 50)
        band = zero_band(spectrum, freq, 49, 51)
        _, mean5_amp = amplitude_spectrum(mean5, fs)
        _, notch_amp = amplitude_spectrum(notch, fs)
        _, band_amp = amplitude_spectrum(band, fs)

        ref = reference[reference["run_id"] == run_id].sort_values("sample")
        ref_shaft = ref["shaft_mm_s"].to_numpy()
        ref_second = ref["second_mm_s"].to_numpy()
        ref_sum = ref_shaft + ref_second
        _, ref_second_amp = amplitude_spectrum(ref_second, fs)

        useful = parts["first"] + parts["second"]
        part = slice(4, n - 4)

        row = {
            "run_id": run_id,
            "variant": runs.loc[i, "variant"],
            "mode": runs.loc[i, "mode"],
            "repeat": int(runs.loc[i, "repeat"]),
            "k1": k1,
            "f1_hz": freq[k1],
            "rpm": 60 * freq[k1],
            "amp_f1": amplitude[k1],
            "amp_f2": amplitude[k2],
            "amp_50": amplitude[k50],
            "amp_f2_after_band": band_amp[k2],
            "ref_amp_f2": ref_second_amp[k2],
            "rmse_useful": rmse(useful[part], ref_sum[part]),
            "rmse_source": rmse(x[part], ref_sum[part]),
            "rmse_mean5": rmse(mean5[part], ref_sum[part]),
            "rmse_notch": rmse(notch[part], ref_sum[part]),
            "rmse_band": rmse(band[part], ref_sum[part]),
            "sum_error": float(np.max(np.abs(x - sum(parts.values())))),
        }
        for name, amp_after in (("notch", notch_amp), ("band", band_amp), ("mean5", mean5_amp)):
            for label, k in (("f1", k1), ("f2", k2), ("50", k50)):
                row[f"keep_{label}_{name}"] = retention(amplitude[k], amp_after[k])
        metric_rows.append(row)

        components = pd.DataFrame({
            "run_id": run_id,
            "sample": g["sample"].to_numpy(),
            "t_s": g["t_s"].to_numpy(),
            "velocity_mm_s": x,
            "mean5_mm_s": mean5,
            "drift_mm_s": parts["drift"],
            "first_mm_s": parts["first"],
            "second_mm_s": parts["second"],
            "mains_mm_s": parts["mains"],
            "residual_mm_s": parts["residual"],
        })
        component_frames.append(components)
        series[run_id] = {
            "x": x, "fs": fs, "freq": freq, "amplitude": amplitude,
            "k1": k1, "k2": k2, "k50": k50, "parts": parts,
            "mean5": mean5, "notch": notch, "band": band,
            "ref_second": ref_second,
        }

    components = pd.concat(component_frames, ignore_index=True)
    components.to_csv(ROOT / "components.csv", index=False)
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(ROOT / "metrics.csv", index=False)

    summary_rows = []
    for (variant, mode), g in metrics.groupby(["variant", "mode"]):
        m2, s2 = g["amp_f2"].mean(), sem(g["amp_f2"])
        mb, sb = g["amp_f2_after_band"].mean(), sem(g["amp_f2_after_band"])
        summary_rows.append({
            "variant": variant,
            "mode": mode,
            "repeats": len(g),
            "f1_hz": g["f1_hz"].mean(),
            "rpm": g["rpm"].mean(),
            "amp_f2_mean": m2,
            "amp_f2_2sem": 2 * s2,
            "amp_f2_low": m2 - 2 * s2,
            "amp_f2_high": m2 + 2 * s2,
            "ref_amp_f2_mean": g["ref_amp_f2"].mean(),
            "amp_f2_band_mean": mb,
            "amp_f2_band_high": mb + 2 * sb,
            "decision": decision(m2, s2),
            "decision_band": decision(mb, sb),
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(ROOT / "summary.csv", index=False)

    return clean, runs, reference, metrics, summary, series


def plot_spectra(series):
    fig, axes = plt.subplots(2, 1, figsize=(10, 7))
    for ax, run_id in zip(axes, ("even-low-1", "even-high-1")):
        s = series[run_id]
        ax.plot(s["freq"], s["amplitude"], lw=0.8)
        for k, label in ((s["k1"], "f1"), (s["k2"], "2f1"), (s["k50"], "50 Гц")):
            ax.plot(s["freq"][k], s["amplitude"][k], "ro")
            ax.annotate(f"{label}={s['freq'][k]:.2f} Гц", (s["freq"][k], s["amplitude"][k]),
                        xytext=(5, 5), textcoords="offset points")
        mode = "high" if "high" in run_id else "low"
        ax.set_title(f"Спектр виброскорости, режим {mode}, {run_id}")
        ax.set_xlabel("Частота, Гц")
        ax.set_ylabel("Амплитуда, мм/с")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "spectra.png", dpi=140)
    plt.close(fig)


def plot_zoom(series):
    s = series["even-high-1"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 9))
    for ax, seconds in zip(axes, (1, 2, 4)):
        n = int(seconds * s["fs"])
        freq, amplitude = amplitude_spectrum(s["x"][:n], s["fs"])
        visible = (freq >= 46) & (freq <= 54)
        ax.vlines(freq[visible], 0, amplitude[visible], color="gray", lw=0.7)
        ax.plot(freq[visible], amplitude[visible], "o-", ms=3)
        ax.set_title(f"46–54 Гц, длительность {seconds} с, Δf = {s['fs'] / n:.2f} Гц (even-high-1, repeat 1)")
        ax.set_xlabel("Частота, Гц")
        ax.set_ylabel("Амплитуда, мм/с")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "zoom_46_54.png", dpi=140)
    plt.close(fig)


def plot_components(series):
    s = series["even-high-1"]
    t = np.arange(len(s["x"])) / s["fs"]
    part = (t >= 0) & (t <= 0.25)
    items = [
        ("Исходная запись", s["x"]),
        ("Дрейф нуля (фрагмент)", s["parts"]["drift"]),
        ("Первая гармоника f1", s["parts"]["first"]),
        ("Вторая гармоника 2f1", s["parts"]["second"]),
        ("Сетевая наводка 50 Гц", s["parts"]["mains"]),
        ("Остаток", s["parts"]["residual"]),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(11, 8), sharex=True)
    for ax, (title, y) in zip(axes.ravel(), items):
        ax.plot(t[part], y[part], lw=0.9)
        ax.set_title(f"{title} (even-high-1, repeat 1)")
        ax.set_ylabel("Виброскорость, мм/с")
        ax.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("Время, с")
    fig.tight_layout()
    fig.savefig(FIGURES / "components.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(t, s["parts"]["drift"], lw=0.9)
    ax.set_title("Дрейф нуля за весь прогон (even-high-1, repeat 1)")
    ax.set_xlabel("Время, с")
    ax.set_ylabel("Виброскорость, мм/с")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "drift_full.png", dpi=140)
    plt.close(fig)


def plot_second_check(series):
    s = series["even-high-1"]
    t = np.arange(len(s["x"])) / s["fs"]
    part = (t >= 0) & (t <= 0.25)
    after_band = zero_band(np.fft.rfft(s["x"]), s["freq"], 49, 51)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(t[part], s["parts"]["second"][part], label="Восстановленная 2-я гармоника")
    axes[0].plot(t[part], s["ref_second"][part], "--", label="Эталон")
    axes[0].set_title("Вторая гармоника и эталон (even-high-1, repeat 1)")
    axes[0].set_ylabel("Виброскорость, мм/с")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(t[part], after_band[part], color="tab:red")
    axes[1].set_title("Что осталось после удаления полосы 49–51 Гц (even-high-1, repeat 1)")
    axes[1].set_xlabel("Время, с")
    axes[1].set_ylabel("Виброскорость, мм/с")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "second_check.png", dpi=140)
    plt.close(fig)


def extra_scipy(series):
    s = series["even-high-1"]
    print("\nДополнительно (SciPy find_peaks, prominence=0.5, even-high-1):")
    for distance in (1, 4):
        peaks, _ = find_peaks(s["amplitude"], prominence=0.5, distance=distance)
        found = [(round(float(s["freq"][i]), 2), round(float(s["amplitude"][i]), 2)) for i in peaks]
        print(f"  distance={distance}: {found}")


def main():
    FIGURES.mkdir(exist_ok=True)
    clean, runs, reference, metrics, summary, series = analyze()

    print("Дефекты по прогонам:")
    print(pd.read_csv(ROOT / "defects.csv").to_string(index=False))
    print("\nСводка по режимам:")
    print(summary.round(3).to_string(index=False))

    s = series["even-high-1"]
    print(f"\nПроверка суммы пяти составляющих: max|ошибка| = {metrics['sum_error'].max():.2e} мм/с")
    print("\nДлительности наблюдения для even-high-1 (Δf и попадание в узлы):")
    for seconds in (1, 2, 4):
        n = int(seconds * s["fs"])
        freq, _ = amplitude_spectrum(s["x"][:n], s["fs"])
        print(f"  {seconds} с: Δf={s['fs'] / n:.2f} Гц, "
              f"узлы 2f1={round(2 * s['freq'][s['k1']] * seconds) / seconds:.2f} Гц, "
              f"50={round(50 * seconds) / seconds:.2f} Гц")

    plot_spectra(series)
    plot_zoom(series)
    plot_components(series)
    plot_second_check(series)
    extra_scipy(series)


if __name__ == "__main__":
    main()
