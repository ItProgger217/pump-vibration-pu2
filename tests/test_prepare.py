import numpy as np
import pandas as pd
import pytest

from src.prepare import fill_missing, prepare


def make_runs():
    return pd.DataFrame([{
        "run_id": "r", "variant": "even", "mode": "low", "repeat": 1,
        "fs_hz": 4.0, "n_samples": 4,
        "sensitivity_mv_per_mm_s": 4.0, "gain": 40,
    }])


def test_fill_single_gap():
    result = fill_missing([-0.4, np.nan, 0.2])
    assert result[1] == pytest.approx(-0.1)


def test_fill_edge_raises():
    with pytest.raises(ValueError):
        fill_missing([np.nan, 1.0, 2.0])


def test_fill_double_gap_raises():
    with pytest.raises(ValueError):
        fill_missing([0.0, np.nan, np.nan, 3.0])


def test_time_restore_keeps_voltage_and_fills_missing():
    signals = pd.DataFrame([
        {"run_id": "r", "sample": 0, "t_s": "0.0", "voltage_v": "0.1"},
        {"run_id": "r", "sample": 1, "t_s": "-1.0", "voltage_v": "0.2"},
        {"run_id": "r", "sample": 3, "t_s": "0.75", "voltage_v": "0.4"},
    ])

    clean, _, _ = prepare(signals, make_runs())

    assert np.allclose(
        [clean["t_s"], clean["voltage_v"]],
        [[0.0, 0.25, 0.5, 0.75], [0.1, 0.2, 0.3, 0.4]],
    )


def test_err_replaced_by_neighbors():
    signals = pd.DataFrame([
        {"run_id": "r", "sample": 0, "t_s": "0.0", "voltage_v": "0.1"},
        {"run_id": "r", "sample": 1, "t_s": "0.25", "voltage_v": "ERR"},
        {"run_id": "r", "sample": 2, "t_s": "0.5", "voltage_v": "0.5"},
        {"run_id": "r", "sample": 3, "t_s": "0.75", "voltage_v": "0.7"},
    ])

    clean, log, _ = prepare(signals, make_runs())

    assert clean.loc[1, "voltage_v"] == pytest.approx(0.3) and log.loc[0, "reason"] == "ERR"
