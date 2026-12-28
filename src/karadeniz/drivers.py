"""Deniz seviyesini etkileyen değişkenler: su dengesi, sterik yükseklik ve otokorelasyon düzeltmeli korelasyon."""

import numpy as np
import pandas as pd

from karadeniz.regions import weighted_mean_series
from karadeniz.trend import design

FLOWS = ["nehir", "yagis", "buhar"]


def black_sea_mask(LAT, LON):
    """Azak Denizi ve Marmara dışında kalan hücreler."""
    return ~((LAT > 45.4) & (LON > 34.3)) & ~((LAT < 41.13) & (LON < 29.0))


def basin_sla(da):
    """Azak ve Marmara hariç havza ortalaması, cm, aylık seri."""
    LON, LAT = np.meshgrid(da.longitude.values, da.latitude.values)
    s, _ = weighted_mean_series(da, black_sea_mask(LAT, LON))
    return pd.Series(100 * s, pd.DatetimeIndex(da.time.values), name="SLA")


def load_water(path):
    """30_fetch_drivers.py çıktısı su_dengesi.csv -> nehir, yağış, buharlaşma, net (mm/ay) ve tuna (m³/s)."""
    d = pd.read_csv(path, comment="#", index_col=0)
    d.index = pd.to_datetime(d.index)
    d = d[d.evs_ortalama.notna()]
    area = (d.evs_toplam / d.evs_ortalama).median()  # m²
    mm = 86400 * 30.44 / area
    out = pd.DataFrame(
        {
            "tuna": d.friver_tuna_toplam / 1000,
            "nehir": d.friver_toplam * mm,
            "yagis": d.pr_toplam * mm,
            "buhar": d.evs_toplam * mm,
        }
    )
    out["net"] = out.nehir + out.yagis - out.buhar
    return out


def anomaly(series, trend=True):
    """Mevsim döngüsü (ve istenirse doğrusal trend) çıkarılmış seri. Eksik aylar atlanır."""
    g = series.dropna()
    X = design((g.index.year + (g.index.month - 1) / 12).to_numpy(), g.index.month)
    if not trend:
        X = X[:, [0, 2, 3, 4, 5]]
    return pd.Series(g - X @ np.linalg.lstsq(X, g.to_numpy(), rcond=None)[0], g.index).reindex(series.index)


def corr_ci(x, y, lags=24):
    """Korelasyon ve %95 aralığı. x, y: (T,) veya (T, N). Etkin örnek sayısı iki serinin otokorelasyonundan gelir."""
    x, y = [(v - v.mean(0)) / v.std(0) for v in (np.asarray(x, float), np.asarray(y, float))]
    n, r, s = len(x), (x * y).mean(0), 0.0
    for k in range(1, lags + 1):
        s = s + (1 - k / n) * (x[k:] * x[:-k]).mean(0) * (y[k:] * y[:-k]).mean(0)
    half = 1.96 / np.sqrt(np.clip(n / (1 + 2 * s), 4, n) - 3)
    return r, np.tanh(np.arctanh(r) - half), np.tanh(np.arctanh(r) + half)


def annual_table(sla, water, last=2024):
    """Yıllık deniz seviyesi (mm) ve bir ay önceki su akılarının mevsimsiz yıllık ortalaması (mm/ay)."""
    s = 10 * sla[: str(last)]
    out = pd.DataFrame({"SLA": s.groupby(s.index.year).mean()})
    for c in FLOWS:
        x = water[c].reindex(sla.index)
        x = (x - x.groupby(x.index.month).transform("mean")).interpolate().shift(1).bfill()[: str(last)]
        out[c] = x.groupby(x.index.year).mean()
    return out


def corrected_trend(table, flows):
    """Verilen akıların etkisi ayıklanmış yıllık trend: eğim, standart hata (mm/yıl), kalıntı (mm)."""
    t = table.index.to_numpy(float)
    X = np.column_stack([np.ones(len(t)), t - t.mean(), table[list(flows)]])
    y = table.SLA.to_numpy()
    c = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ c
    s2 = e @ e / (len(y) - X.shape[1])
    return c[1], np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1]), np.sqrt(s2)


def steric_heights(ds, max_depth=200):
    """derin_yillik.nc profilinden yıllık termosterik, halosterik ve sterik yükseklik anomalisi (mm)."""
    import gsw

    z = ds.depth.values.astype(float)
    T, S, A = [ds[k].values.astype(float) for k in ("thetao_profil", "so_profil", "alan")]
    A = A[0]
    ok = np.isfinite(T).all(0) & np.isfinite(S).all(0) & (A > 0)
    z, T, S, A = z[ok], T[:, ok], S[:, ok], A[ok]
    edge = np.r_[0, (z[1:] + z[:-1]) / 2, z[-1]]
    w = np.diff(edge) * A / A[0] * (z <= max_depth)  # yüzey alanına göre ağırlıklı kalınlık
    p = gsw.p_from_z(-z, 43)
    SA = gsw.SA_from_SP(S, p, 34, 43)
    CT = gsw.CT_from_pt(SA, T)
    sm, tm = SA.mean(0), CT.mean(0)
    v0 = gsw.specvol(sm, tm, p)
    h = {
        k: 1000 * ((gsw.specvol(*v, p) / v0 - 1) * w).sum(1)
        for k, v in {"termosterik": (sm, CT), "halosterik": (SA, tm), "sterik": (SA, CT)}.items()
    }
    return pd.DataFrame(h, index=ds.yil.values)


def weighted_quantile(x, w, q):
    i = np.argsort(x)
    return np.interp(q, np.cumsum(w[i]) / w.sum(), x[i])


__all__ = [
    "FLOWS",
    "annual_table",
    "anomaly",
    "basin_sla",
    "black_sea_mask",
    "corr_ci",
    "corrected_trend",
    "load_water",
    "steric_heights",
    "weighted_quantile",
]
