import numpy as np
import pytest
from conftest import TREND_MM_YIL

from karadeniz.data import fully_valid, load_sla, time_axes
from karadeniz.forecast import ar_predict, block_bootstrap, fit_base
from karadeniz.regions import BOXES, POINTS, haversine_km, region_masks, weighted_mean_series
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


def test_ar_modeli_bilinen_katsayiyi_kullanir():
    rng = np.random.default_rng(2)
    R = np.zeros((600, 3))
    for i in range(1, 600):
        R[i] = 0.8 * R[i - 1] + rng.normal(0, 1, 3)
    origins = np.arange(500, 599)
    for pooled in (False, True):
        p = ar_predict(R, origins, 500, 1, order=1, pooled=pooled)
        assert p / R[origins] == pytest.approx(np.full(p.shape, 0.8), abs=0.12)


def test_tahmin_egitim_sonrasini_gormez():
    """Eğitim dönemi sonrasını değiştirmek, taban ve AR katsayılarını değiştirmemeli."""
    rng = np.random.default_rng(3)
    Y = rng.normal(0, 1, (120, 2))
    Z = Y.copy()
    Z[100:] += 50
    t, m = 2000 + np.arange(120) / 12, np.arange(120) % 12 + 1
    assert fit_base(Y, t, m, 100) == pytest.approx(fit_base(Z, t, m, 100))
    o = np.array([99])
    assert ar_predict(Y, o, 100, 3) == pytest.approx(ar_predict(Z, o, 100, 3))


def test_bootstrap_araligi():
    rng = np.random.default_rng(4)
    ref = rng.uniform(1, 2, 120)
    gain, lo, hi = block_bootstrap(ref, ref * 0.81)
    assert (gain, lo, hi) == pytest.approx((10, 10, 10))
    gain, lo, hi = block_bootstrap(ref, rng.permutation(ref))
    assert lo < 0 < hi
