"""Betikler uçtan uca, küçük yapay veriyle çalışıyor mu?"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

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


def test_hava_verisi(nc_path, era5_dir, tmp_path):
    """Deniz seviyesine bir önceki ayın rüzgârı eklenince kazanç geçmiş rüzgârda bulunmalı, başka yerde bulunmamalı."""
    ds = xr.open_dataset(nc_path).load()
    wind = xr.open_dataset(era5_dir / "era5_wind_msl.nc").ty.mean(("latitude", "longitude"))
    ds["sla"] = ds.sla + 0.03 * wind.shift(time=1, fill_value=0)
    windy = tmp_path / "ruzgarli.nc"
    ds.to_netcdf(windy)
    run("12_weather_test.py", "--nc", windy, "--era5", era5_dir, "--out", tmp_path, "--boot", 200)
    tab = pd.read_csv(tmp_path / "weather_test.csv")
    all3 = "rüzgâr + basınç + yağış"
    gain = tab.set_index(["ufuk_ay", "bilgi", "hava"]).rmse_azalmasi_yuzde
    assert gain[1, "geçmiş hava", "rüzgâr"] > 50
    assert abs(gain[1, "geçmiş hava", "basınç"]) < 10
    assert abs(gain[1, "bilinen gelecek, yalnız hedef ay", all3]) < 10
    assert abs(gain[3, "geçmiş hava", all3]) < 10
    assert gain[3, "bilinen gelecek, hedef aya kadar her ay", all3] > 50
    assert gain[1, "denetim: 5 yıl kaydırılmış hava", all3] < 10


def test_havali_convlstm(nc_path, era5_dir, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    common = ("--nc", nc_path, "--era5", era5_dir, "--out", tmp_path)
    fast = ("--epochs", 1, "--filters", 2, "--seeds", 1)
    run("09_convlstm_ablation.py", *common, *fast, "--variants", "temel", "hava", "hava_uzerine")
    run("12_weather_test.py", *common, "--boot", 200)
    tab = pd.read_csv(tmp_path / "weather_convlstm.csv")
    assert {"ConvLSTM", "ConvLSTM + hava", "AR(2) + hava + ConvLSTM düzeltmesi", "AR(2) + hava"} <= set(tab.model)
    assert tab.rmse_cm.notna().all()
