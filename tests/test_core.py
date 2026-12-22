import numpy as np
import pytest
from conftest import TREND_MM_YIL

from karadeniz.data import fully_valid, load_sla, time_axes
from karadeniz.regions import BOXES, POINTS, haversine_km, region_masks, weighted_mean_series
from karadeniz.sst import load_sst, nearest_cells
from karadeniz.trend import trend_ar1


def test_trend_bilinen_egimi_bulur(nc_path):
    da = load_sla(nc_path)
    tyear, months = time_axes(da)
    series, n = weighted_mean_series(da, np.ones(da.shape[1:], bool))
    r = trend_ar1(series, tyear, months)
    assert n == da.shape[1] * da.shape[2] - 4
    assert r["slope"][0] == pytest.approx(TREND_MM_YIL, abs=0.05)


def test_ar1_duzeltmesi_hatayi_buyutur():
    rng = np.random.default_rng(1)
    n = 400
    noise = np.zeros(n)
    for i in range(1, n):
        noise[i] = 0.7 * noise[i - 1] + rng.normal(0, 0.03)
    tyear = 1993 + np.arange(n) / 12
    months = np.arange(n) % 12 + 1
    r = trend_ar1(noise, tyear, months)
    assert 0.5 < r["r1"][0] < 0.85
    assert r["neff"][0] < n / 2
    assert r["se"][0] > 1.5 * r["se_naive"][0]


def test_kara_hucreleri_disarida_kalir(nc_path):
    full = fully_valid(load_sla(nc_path))
    assert not full[:2, :2].any()
    assert full.sum() == full.size - 4


def test_haversine_bir_derece_enlem():
    assert haversine_km(42.0, 35.0, 43.0, 35.0) == pytest.approx(111.2, abs=0.1)


def test_bolge_maskeleri(nc_path):
    da = load_sla(nc_path)
    lon, lat = np.meshgrid(da.longitude.values, da.latitude.values)
    masks = region_masks(lat, lon, 50, basin="Tum havza")
    assert list(masks) == ["Tum havza", *POINTS, *BOXES]
    assert masks["Tum havza"].all()
    assert all(m.any() for m in masks.values())


def test_sst_okuma(sst_dir):
    time, lat, lon, values = load_sst(sst_dir)
    assert str(time[0].date()) == "1993-01-01" and str(time[-1].date()) == "2026-10-01"
    assert values.shape == (406, 26 * 59 - 1)  # kara hücresi ve ortalama satırı yok
    tyear = (time.year + (time.month - 1) / 12).to_numpy()
    r = trend_ar1(values.mean(1), tyear, time.month.to_numpy())
    assert r["slope"][0] / 100 == pytest.approx(0.6, abs=0.02)  # °C/10 yıl


def test_en_yakin_hucre_uzaktakini_eler():
    index, near = nearest_cells(np.array([42.0, 43.0]), np.array([30.0, 30.0]), np.array([42.05, 46.0]), [30.0, 36.0])
    assert index[0] == 0
    assert near.tolist() == [True, False]
