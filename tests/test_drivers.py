"""Su dengesi, sterik, AR6 ve sürücülü tahmin betikleri; hepsi yapay veriyle."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from test_scripts import run

from karadeniz.drivers import (
    black_sea_mask,
    corr_ci,
    load_grdc,
    monthly_trend,
    steric_heights,
    topex_a_drift,
    warming,
    weighted_quantile,
)


@pytest.fixture(scope="module")
def drivers(tmp_path_factory):
    out = tmp_path_factory.mktemp("suruculer")
    rng = np.random.default_rng(1)
    t = pd.date_range("1993-01-01", "2025-07-01", freq="MS")
    d = {}
    for v, m in {"evs": 2.8e-5, "friver": 2.5e-5, "pr": 1.9e-5}.items():
        x = m * (1 + 0.2 * rng.normal(size=len(t)))
        x[-2:] = np.nan
        d |= {f"{v}_ortalama": x, f"{v}_toplam": np.nan_to_num(x * 4e11), f"{v}_tuna_toplam": np.nan_to_num(x * 1e10)}
    with open(out / "su_dengesi.csv", "w", encoding="utf-8") as f:
        f.write("# birimler\n")
        pd.DataFrame(d, index=t.strftime("%Y-%m")).to_csv(f, index_label="ay")
    lat, lon = np.arange(40.85, 47, 0.2), np.arange(27.3, 42, 0.2)
    dims, co = ("time", "latitude", "longitude"), {"time": t, "latitude": lat, "longitude": lon}
    stress = {k: (dims, rng.normal(0, 0.05, (len(t), len(lat), len(lon)))) for k in ("tauuo", "tauvo")}
    xr.Dataset(stress, coords=co).to_netcdf(out / "ruzgar_aylik.nc")
    so = {"so": (dims, rng.normal(18, 0.2, (len(t), len(lat), len(lon))))}
    xr.Dataset(so, coords=co).to_netcdf(out / "tuzluluk_zos_aylik.nc")
    profile(0.02, 0.0).to_netcdf(out / "derin_yillik.nc")
    ar6 = {"yil": np.arange(2020, 2101, 10), "istasyon": np.array(["x"])}
    for sc in ("ssp126", "ssp245", "ssp370", "ssp585"):
        rate = rng.normal(3, 2, 500)[:, None]
        for wf in ("1e", "2e"):
            ar6[f"{sc}_toplam_{wf}"] = rate * (ar6["yil"] - 2004.5)
    np.savez(out / "ipcc_parcalar.npz", **ar6)
    return out


def profile(warming, salting):
    """Her yıl `warming` °C ısınan ve `salting` tuzlanan, derinlikte sabit sütun."""
    year, z = np.arange(1993, 2025), np.array([1.0, 25, 75, 150, 400])
    k = (year - 1993)[:, None] * np.ones(len(z))
    return xr.Dataset(
        {
            "thetao_profil": (("yil", "depth"), 10 + warming * k),
            "so_profil": (("yil", "depth"), 18 + salting * k),
            "alan": (("yil", "depth"), np.ones_like(k)),
        },
        coords={"yil": year, "depth": z},
    )


def test_isinma_yukseltir_tuzlanma_alcaltir():
    warm, salt = steric_heights(profile(0.02, 0)), steric_heights(profile(0, 0.02))
    assert warm.sterik.iloc[-1] > warm.sterik.iloc[0] and np.allclose(warm.halosterik, 0, atol=1e-6)
    assert salt.sterik.iloc[-1] < salt.sterik.iloc[0]


def test_maske_ve_agirlikli_yuzdelik():
    assert black_sea_mask(np.array([43.0, 46.5, 41.05]), np.array([35.0, 37.0, 28.0])).tolist() == [True, False, False]
    x = np.arange(1001.0)
    assert abs(weighted_quantile(x, np.ones(1001), 0.5) - 500) < 1
    assert weighted_quantile(x, (x > 800).astype(float), 0.5) > 800


def test_otokorelasyon_araligi_genisletir():
    rng = np.random.default_rng(0)
    white = rng.normal(size=(400, 2))
    red = np.zeros_like(white)
    for i in range(1, 400):
        red[i] = 0.9 * red[i - 1] + white[i]
    width = [np.subtract(*corr_ci(v[:, 0], v[:, 1])[:0:-1]) for v in (white, red)]
    assert width[1] > 1.5 * width[0]


def test_su_dengesi_ve_ar6(nc_path, drivers, tmp_path):
    run("31_water_balance.py", "--nc", nc_path, "--drivers", drivers, "--out", tmp_path)
    trend = pd.read_csv(tmp_path / "water_corrected_trend.csv").trend_mm_yil
    assert np.allclose(trend, 3.0, atol=0.2)
    run("34_ar6_constrained.py", "--nc", nc_path, "--drivers", drivers, "--out", tmp_path)
    r = pd.read_csv(tmp_path / "ar6_constrained.csv").query("yil == 2100 and senaryo == 'ssp245'").set_index("kisit")
    width = r.p97_5 - r.p2_5
    assert width["uc_akim"] < 0.5 * width["kisitsiz"]
    assert abs(r.orta_cm["uc_akim"] - 0.3 * 95.5) < 3


def test_sterik_ve_tahmin(nc_path, drivers, tmp_path):
    run("33_steric.py", "--drivers", drivers, "--out", tmp_path)
    assert (tmp_path / "steric_trend.csv").exists()
    run("35_driver_forecast.py", "--nc", nc_path, "--drivers", drivers, "--out", tmp_path)
    f = pd.read_csv(tmp_path / "driver_forecast.csv")
    assert len(f) == 16 and f.rmse_cm.notna().all()


def test_sst_haritasi(nc_path, tmp_path):
    lat, lon = np.arange(41.125, 47, 0.25), np.arange(27.125, 42, 0.25)
    (tmp_path / "oisst").mkdir()
    rng = np.random.default_rng(2)
    for y in range(1993, 1998):
        t = pd.date_range(f"{y}-01-01", f"{y}-12-31")
        x = 15 + rng.normal(size=(len(t), len(lat), len(lon)))
        xr.Dataset({"sst": (("time", "lat", "lon"), x)}, coords={"time": t, "lat": lat, "lon": lon}).to_netcdf(
            tmp_path / "oisst" / f"{y}.nc"
        )
    run("32_sst_correlation.py", "--nc", nc_path, "--oisst", tmp_path / "oisst", "--out", tmp_path, "--min-cells", 1)
    assert (tmp_path / "sst_correlation_map.png").exists()


def test_isinma_senaryoya_gore_artar():
    ramp = np.linspace(1, 3, 45)
    low, high = (warming(np.r_[ramp, np.linspace(3, f, 76)]) for f in (2.5, 8.5))
    assert np.allclose(low[:45], high[:45]) and high[-1] > low[-1] + 2
    assert 2.5 < warming(np.full(3000, 3.39))[-1] < 3.05  # denge: zorlama / 1,13


def test_tuna_istasyonu_ve_ssp_modeli(nc_path, drivers, tmp_path):
    pytest.importorskip("pyarrow")
    t = pd.date_range("1991-01-01", "2025-12-01", freq="MS")
    flow = np.where(t.year == 2022, -999.0, 6000.0 + 500 * np.sin(np.arange(len(t))))
    lines = [f"{d:%Y-%m}-00;--:--; {v:10.3f};   -999.000;   0" for d, v in zip(t, flow)]
    head = "# GRDC\nYYYY-MM-DD;hh:mm; Original; Calculated; Flag\n"
    (tmp_path / "grdc.txt").write_text(head + "\n".join(lines), encoding="latin-1")
    assert load_grdc(tmp_path / "grdc.txt").isna().sum() == 12
    common = ("--nc", nc_path, "--drivers", drivers, "--out", tmp_path)
    run("36_danube_station.py", *common, "--grdc", tmp_path / "grdc.txt")
    assert pd.read_csv(tmp_path / "danube_station.csv").istasyon.notna().sum() >= 10

    years = np.repeat(np.arange(1980, 2101), 12)
    d = [pd.DataFrame({"scenario": s, "year": years, "erf_total_wm2": 1 + k * (years - 1980) / 120})
         for s, k in (("ssp126", 2), ("ssp245", 4), ("ssp370", 6), ("ssp585", 8))]  # fmt: skip
    pd.concat(d).to_parquet(tmp_path / "ssp.parquet")
    run("37_ssp_forcing.py", *common, "--ssp", tmp_path / "ssp.parquet")
    r = pd.read_csv(tmp_path / "ssp_forcing.csv").query("yil == 2100 and ayiklanan == 'yok'")
    line = r[r.bicim == "dogrusal"].orta_cm
    assert np.allclose(line, 0.3 * 95.5, atol=1.5)
    assert (r[r.bicim == "hiz~sicaklik"].orta_cm.to_numpy() > 0).all()


def test_butun_verili_convlstm(nc_path, drivers, tmp_path):
    pytest.importorskip("torch")
    lat, lon = np.arange(40.875, 47.2, 0.25), np.arange(27.125, 42.2, 0.25)
    (tmp_path / "oisst").mkdir()
    rng = np.random.default_rng(3)
    for y in range(1993, 2019):
        t = pd.date_range(f"{y}-01-01", periods=12, freq="MS")
        x = 15 + rng.normal(size=(12, len(lat), len(lon)))
        xr.Dataset({"sst": (("time", "lat", "lon"), x)}, coords={"time": t, "lat": lat, "lon": lon}).to_netcdf(
            tmp_path / "oisst" / f"{y}.nc"
        )
    run("38_convlstm_all_inputs.py", "--nc", nc_path, "--drivers", drivers, "--oisst", tmp_path / "oisst",
        "--out", tmp_path, "--seeds", 1, "--epochs", 1, "--filters", 2)  # fmt: skip
    r = pd.read_csv(tmp_path / "convlstm_all_inputs.csv")
    assert set(r.ufuk_ay) == {1, 3, 6, 12} and r.rmse_cm.notna().all()


def test_uydu_kaymasi_duzeltmesi():
    t = pd.date_range("1993-01-01", "2022-12-01", freq="MS")
    d = topex_a_drift(t)
    assert (d["1999-04":].abs() < 1e-9).all() and d["1993-01":"1993-01"].iloc[0] < -7
    assert d.idxmin().strftime("%Y-%m") in ("1995-07", "1995-08")
    truth = pd.Series(2.0 * (t.year + (t.month - 0.5) / 12), t)
    assert abs(monthly_trend(truth + d - d)[0] - 2.0) < 1e-6
    assert 0.1 < monthly_trend(truth + d)[0] - 2.0 < 0.5


def test_havza_tahmini_ve_denetim(nc_path, drivers, tmp_path):
    common = ("--nc", nc_path, "--drivers", drivers, "--out", tmp_path)
    run("39_basin_projection.py", *common)
    r = pd.read_csv(tmp_path / "basin_trend.csv").query("seri == 'ham' and ilk_yil == 1993")
    assert np.allclose(r.mm_yil, 3.0, atol=0.3)
    p = pd.read_csv(tmp_path / "basin_projection.csv")
    assert set(p.seri) == {"ham", "duzeltilmis"} and (p.p17 <= p.orta_cm).all() and (p.orta_cm <= p.p83).all()

    rng = np.random.default_rng(4)
    t = pd.date_range("2002-04-15", "2018-12-15", freq=pd.DateOffset(months=1))
    lat, lon = np.arange(40.25, 48, 0.5), np.arange(26.25, 43, 0.5)
    lwe = np.broadcast_to(rng.normal(0, 5, len(t))[:, None, None], (len(t), len(lat), len(lon)))
    xr.Dataset({"lwe_thickness": (("time", "lat", "lon"), lwe)}, coords={"time": t, "lat": lat, "lon": lon}).to_netcdf(
        tmp_path / "grace.nc"
    )
    y = np.arange(1993, 2023)
    gauge = {
        "ID": ("g", [215.0]),
        "lat": ("g", [44.1]),
        "lon": ("g", [39.0]),
        "year": ("t", y.astype(float)),
        "TG": (("t", "g"), rng.normal(7000, 30, (30, 1))),
        "IB": (("t", "g"), np.zeros((30, 1))),
    }
    xr.Dataset(gauge).to_netcdf(tmp_path / "gauge.nc")
    run("40_validation.py", *common, "--grace", tmp_path / "grace.nc", "--gauges", tmp_path / "gauge.nc")
    v = pd.read_csv(tmp_path / "validation.csv").set_index("olcut")
    assert abs(v.deger["GRACE-uydu aylik r"]) < 0.3  # bağımsız iki seri


def test_havza_ortalamasi_tahmini(nc_path, drivers, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("pyarrow")
    t = pd.date_range("1980-01-01", "2030-12-01", freq="MS")
    rng = np.random.default_rng(5)
    land = ["era5_tp_mm_day", "era5_hurs_pct", "era5_swvl1_m3m3", "era5_ssrd_wm2", "era5_t2m_mean_K"]
    pd.DataFrame({"scenario": "ssp245", "date": t} | {k: rng.normal(size=len(t)) for k in land}).to_parquet(
        tmp_path / "ssp.parquet"
    )
    run("41_basin_forecast.py", "--nc", nc_path, "--drivers", drivers, "--ssp", tmp_path / "ssp.parquet",
        "--out", tmp_path, "--starts", 2013, "--seeds", 1, "--epochs", 3)  # fmt: skip
    f = pd.read_csv(tmp_path / "basin_forecast.csv")
    assert len(f) == 24 and f.rmse_cm.notna().all()


def test_iklim_modellerinden_ogrenen_ag(nc_path, drivers, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("pyarrow")
    rng = np.random.default_rng(6)
    y = np.arange(1900, 2100)
    final = {"ssp126": 10, "ssp245": 20, "ssp585": 40}
    rows = []
    for m in ("AA-1", "BB-1", "CC-1", "DD-1", "EE-1", "FF-1"):
        k = rng.uniform(0.7, 1.3)
        for sc, top in final.items():
            rise = k * top * np.clip((y - 1990) / 110, 0, None) ** 1.5
            rows.append(pd.DataFrame({"model": m, "senaryo": sc, "yil": y, "zos_cm": 0.0, "zostoga_cm": rise}))
    pd.concat(rows).to_csv(tmp_path / "cmip6.csv", index=False)
    years = np.arange(1980, 2101)
    d = [pd.DataFrame({"scenario": s, "year": years, "erf_total_wm2": 1 + k * (years - 1980) / 120})
         for s, k in (("ssp126", 2), ("ssp245", 4), ("ssp370", 6), ("ssp585", 8))]  # fmt: skip
    pd.concat(d).to_parquet(tmp_path / "ssp.parquet")
    ar6 = dict(np.load(drivers / "ipcc_parcalar.npz"))
    ar6 |= {f"{s}_okyanus": 0.4 * ar6[f"{s}_toplam_1e"] for s in ("ssp126", "ssp245", "ssp370", "ssp585")}
    np.savez(tmp_path / "ipcc_parcalar.npz", **ar6)
    (tmp_path / "su_dengesi.csv").write_bytes((drivers / "su_dengesi.csv").read_bytes())
    g = {"lat": ("g", [44.1]), "lon": ("g", [39.0]), "year": ("t", np.arange(1993.0, 2023))}
    g |= {k: (("t", "g"), np.linspace(0, 40, 30)[:, None]) for k in ("SLF", "GRD")}
    xr.Dataset(g).to_netcdf(tmp_path / "gauge.nc")
    run("43_climate_model_ai.py", "--nc", nc_path, "--drivers", tmp_path, "--ssp", tmp_path / "ssp.parquet",
        "--gauges", tmp_path / "gauge.nc", "--cmip6", tmp_path / "cmip6.csv", "--out", tmp_path,
        "--seeds", 1, "--epochs", 60, "--copies", 3)  # fmt: skip
    p = pd.read_csv(tmp_path / "climate_ai_projection.csv").query("yil == 2100")
    assert len(p) == 4 and p.toplam_cm.is_monotonic_increasing
