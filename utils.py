"""Ortak yardımcı fonksiyonlar (veri yükleme, trend + AR(1) düzeltmeli hata payı)."""
import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats


def load_sla(path, var="sla"):
    """Kırpılmış altimetri NetCDF'ini (time, latitude, longitude) yükler; dolgu değerleri NaN olur."""
    ds = xr.open_dataset(path)
    da = ds[var]
    da = da.where(np.abs(da) < 1e5)
    return da.sortby("latitude").sortby("longitude")


def time_axes(da):
    t = pd.DatetimeIndex(da["time"].values)
    return (t.year + (t.month - 1) / 12).to_numpy(), t.month.to_numpy()


def design(tyear, months, seasonal=True, t0=2010.0):
    """Sütunlar: sabit, doğrusal trend, (yıllık + yarıyıllık harmonikler)."""
    cols = [np.ones_like(tyear, dtype=float), tyear - t0]
    if seasonal:
        w = 2 * np.pi * (np.asarray(months) - 1) / 12
        cols += [np.sin(w), np.cos(w), np.sin(2 * w), np.cos(2 * w)]
    return np.column_stack(cols)


def trend_ar1(Y, tyear, months, seasonal=True):
    """
    Y: (T, N) metre, NaN içermemeli. Her sütun için trend (mm/yıl) ve AR(1) düzeltmeli hata.
    n_eff = n (1-r1)/(1+r1);  se = se_naive * sqrt(n/n_eff);  CI = t(n_eff-p) * se
    """
    Y = np.asarray(Y, float)
    if Y.ndim == 1:
        Y = Y[:, None]
    X = design(tyear, months, seasonal)
    n, p = X.shape
    B = np.linalg.lstsq(X, Y, rcond=None)[0]
    E = Y - X @ B
    sig2 = (E ** 2).sum(0) / (n - p)
    se_naive = np.sqrt(sig2 * np.linalg.inv(X.T @ X)[1, 1])
    r1 = np.clip((E[1:] * E[:-1]).sum(0) / (E ** 2).sum(0), 0.0, 0.99)
    neff = n * (1 - r1) / (1 + r1)
    se = se_naive * np.sqrt(n / neff)
    crit = stats.t.ppf(0.975, np.maximum(neff - p, 2))
    return dict(slope=B[1] * 1e3, se=se * 1e3, se_naive=se_naive * 1e3,
                ci=crit * se * 1e3, r1=r1, neff=neff)


def fully_valid(da):
    return da.notnull().all("time").values


def weighted_mean_series(da, mask2d):
    """cos(enlem) ağırlıklı alan ortalaması; yalnızca tüm aylarda geçerli hücreler."""
    mask2d = mask2d & fully_valid(da)
    A = da.values
    w = np.cos(np.deg2rad(da.latitude.values))[:, None] * np.ones(A.shape[2])[None, :]
    w = w * mask2d
    if w.sum() == 0:
        return np.full(A.shape[0], np.nan), 0
    return np.nansum(np.where(mask2d, A, 0) * w, axis=(1, 2)) / w.sum(), int(mask2d.sum())


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.deg2rad(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


# Kıyı noktaları (enlem, boylam) -> yarıçap içindeki DENİZ hücreleri
POINTS = {"Zonguldak": (41.45, 31.80), "Sinop": (42.03, 35.15), "Samsun": (41.29, 36.33),
          "Trabzon": (41.00, 39.72), "Rize": (41.02, 40.50)}
# Açık deniz kutuları (lat0, lat1, lon0, lon1) — haritada kontrol edip gerekirse değiştirin
BOXES = {"Bati acik deniz": (42.0, 44.0, 29.5, 32.0), "Dogu acik deniz": (42.0, 43.5, 36.0, 39.0),
         "Merkez acik deniz": (43.0, 44.0, 33.0, 35.5), "Kuzeybati sig": (44.5, 46.0, 30.0, 33.5)}

