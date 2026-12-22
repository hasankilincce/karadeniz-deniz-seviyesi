"""Betikler uçtan uca, küçük yapay veriyle çalışıyor mu?"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def run(name, *args):
    p = subprocess.run([sys.executable, SCRIPTS / name, *map(str, args)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    return p.stdout


@pytest.mark.parametrize(
    ("name", "output"),
    [
        ("01_trend_map.py", "trend_map_cells.csv"),
        ("02_regions.py", "regions_trend.csv"),
        ("05_extrapolate.py", "extrapolation_regions.csv"),
        ("06_figures_en.py", "fig_trend_map_en.png"),
    ],
)
def test_analiz_betikleri(name, output, nc_path, tmp_path):
    run(name, "--nc", nc_path, "--out", tmp_path)
    assert (tmp_path / output).stat().st_size > 0


def test_referans_modeller(nc_path):
    assert "persistence" in run("03_baselines.py", "--nc", nc_path)


def test_senaryolar(nc_path, tmp_path):
    years = np.arange(1993, 2027, 1 / 12)
    gmsl = tmp_path / "gmsl.txt"
    gmsl.write_text("\n".join(f"0 0 {y:.4f} 0 0 {3.4 * (y - 1993):.3f}" for y in years))
    scen = tmp_path / "senaryo.csv"
    pd.DataFrame({"year": [2030, 2050, 2100], "low": [0.1, 0.2, 0.4], "high": [0.12, 0.27, 0.8]}).to_csv(
        scen, index=False
    )
    run("08_scenarios.py", "--nc", nc_path, "--gmsl", gmsl, "--scenarios", scen, "--out", tmp_path)
    assert (tmp_path / "scenario_regions.csv").exists()


def test_convlstm_ve_bolge_tablosu(nc_path, tmp_path):
    pytest.importorskip("torch")
    run("04_convlstm.py", "--nc", nc_path, "--out", tmp_path, "--epochs", 1, "--filters", 2, "--final")
    rmse = pd.read_csv(tmp_path / "convlstm_rmse.csv", index_col=0)
    assert set(rmse.index) == {"ConvLSTM", "trend+season", "persistence", "AR2"}
    npz, future = tmp_path / "convlstm_cell_rmse.npz", tmp_path / "convlstm_future_cells.npz"
    run("07_convlstm_regions.py", "--nc", nc_path, "--npz", npz, "--future", future, "--out", tmp_path)
    assert (tmp_path / "convlstm_future_regions.csv").exists()


def test_kanit_betikleri(nc_path, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    run("09_convlstm_ablation.py", "--nc", nc_path, "--out", tmp_path, "--epochs", 1, "--filters", 2, "--seeds", 1)
    run("10_evidence.py", "--nc", nc_path, "--out", tmp_path, "--rows", 5000, "--boot", 200)
    steps = pd.read_csv(tmp_path / "evidence_steps.csv")
    assert (steps.alt95 <= steps.ust95).all()
    assert "ConvLSTM, AR(2) yerine" in set(steps.adim)
    rmse = pd.read_csv(tmp_path / "evidence_rmse.csv", index_col=0)
    assert rmse.loc["trend+mevsim", "1"] == pytest.approx(1.0, abs=0.1)  # yapay verinin gürültüsü 1 cm
