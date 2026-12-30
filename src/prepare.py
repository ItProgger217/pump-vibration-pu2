import numpy as np
import pandas as pd

from src.processing import to_velocity


def fill_missing(values):
    # Одиночный пропуск заменяется средним двух соседних исправных значений
    values = np.array(values, dtype=float, copy=True)
    bad = np.isnan(values)
    for i in np.where(bad)[0]:
        if i == 0 or i == len(values) - 1:
            raise ValueError(f"Пропуск на границе прогона, sample={i}")
        if bad[i - 1] or bad[i + 1]:
            raise ValueError(f"Несколько пропусков подряд, sample={i}")
        values[i] = (values[i - 1] + values[i + 1]) / 2
    return values


def prepare(signals, runs):
    df = signals.merge(runs, on="run_id", how="left", validate="many_to_one")
    if df["fs_hz"].isna().any():
        raise ValueError("Для части прогонов нет паспорта в runs.csv")
    df["sample"] = df["sample"].astype(int)

    defects = []
    for run_id in runs["run_id"]:
        g = df[df["run_id"] == run_id]
        defects.append({
            "run_id": run_id,
            "order_violations": int((g["sample"].diff() < 0).sum()),
            "exact_duplicates": int(g.duplicated().sum()),
        })

    df = df.drop_duplicates()
    if df.duplicated(["run_id", "sample"], keep=False).any():
        raise ValueError("Разные показания с одним ключом run_id, sample")

    clean_rows = []
    log = []

    for i, run_id in enumerate(runs["run_id"]):
        g = df[df["run_id"] == run_id].sort_values("sample").set_index("sample")
        n = int(runs.loc[i, "n_samples"])
        fs = float(runs.loc[i, "fs_hz"])
        g = g.reindex(range(n))
        missing = g["run_id"].isna().to_numpy()

        voltage = np.full(n, np.nan)
        time = np.arange(n) / fs
        counts = {"blank": 0, "err": 0, "out_of_range": 0, "missing": 0}

        for s in range(n):
            if missing[s]:
                counts["missing"] += 1
                log.append({"run_id": run_id, "sample": s, "field": "voltage_v",
                            "reason": "missing", "old_value": "", "new_value": None})
                continue

            raw_t = str(g.at[s, "t_s"]).strip()
            try:
                t = float(raw_t)
                bad_t = t < 0 or abs(t - s / fs) > 1e-9
            except ValueError:
                bad_t = True
            if bad_t:
                log.append({"run_id": run_id, "sample": s, "field": "t_s",
                            "reason": "bad_timestamp", "old_value": raw_t, "new_value": time[s]})

            raw_v = str(g.at[s, "voltage_v"]).strip()
            if raw_v == "":
                counts["blank"] += 1
                log.append({"run_id": run_id, "sample": s, "field": "voltage_v",
                            "reason": "blank", "old_value": "", "new_value": None})
                continue
            if raw_v == "ERR":
                counts["err"] += 1
                log.append({"run_id": run_id, "sample": s, "field": "voltage_v",
                            "reason": "ERR", "old_value": "ERR", "new_value": None})
                continue
            v = float(raw_v)
            if v < -5 or v > 5:
                counts["out_of_range"] += 1
                log.append({"run_id": run_id, "sample": s, "field": "voltage_v",
                            "reason": "out_of_range", "old_value": v, "new_value": None})
            else:
                voltage[s] = v

        voltage = fill_missing(voltage)

        for entry in log:
            if entry["run_id"] == run_id and entry["field"] == "voltage_v":
                entry["new_value"] = voltage[entry["sample"]]

        if not np.all(np.isfinite(voltage)):
            raise ValueError(f"В прогоне {run_id} остались неконечные значения")
        if not np.allclose(np.diff(time), 1 / fs, atol=1e-12):
            raise ValueError(f"В прогоне {run_id} сбит шаг времени")

        sensitivity = float(runs.loc[i, "sensitivity_mv_per_mm_s"])
        gain = float(runs.loc[i, "gain"])
        velocity = to_velocity(voltage, sensitivity, gain)

        for s in range(n):
            clean_rows.append({
                "run_id": run_id,
                "variant": runs.loc[i, "variant"],
                "mode": runs.loc[i, "mode"],
                "repeat": int(runs.loc[i, "repeat"]),
                "sample": s,
                "t_s": time[s],
                "voltage_v": voltage[s],
                "velocity_mm_s": velocity[s],
            })

        defects[i].update(counts)
        defects[i]["timestamp_errors"] = sum(
            1 for e in log if e["run_id"] == run_id and e["field"] == "t_s"
        )

    clean = pd.DataFrame(clean_rows)
    log_df = pd.DataFrame(log, columns=["run_id", "sample", "field", "reason", "old_value", "new_value"])
    defects_df = pd.DataFrame(defects)

    for i, run_id in enumerate(runs["run_id"]):
        g = clean[clean["run_id"] == run_id]
        n = int(runs.loc[i, "n_samples"])
        fs = float(runs.loc[i, "fs_hz"])
        if len(g) != n or g["sample"].nunique() != n:
            raise ValueError(f"Прогон {run_id}: нужно {n} уникальных отсчётов")
        if not np.allclose(np.diff(g["t_s"]), 1 / fs, atol=1e-12):
            raise ValueError(f"Прогон {run_id}: сбит шаг времени")

    return clean, log_df, defects_df
