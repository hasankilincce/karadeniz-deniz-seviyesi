"""
SST, deniz seviyesi tahminini iyileştiriyor mu? Hücre bazlı AR(2) ile AR(2)+SST aynı test aylarında karşılaştırılır.
Trend+mevsim ve katsayılar yalnızca 2015 sonuna kadarki veriden gelir, test 2016 sonrasıdır.
"gelecek SST" satırı, hedef ayın sıcaklığı önceden bilinseydi ulaşılabilecek üst sınırdır; gerçek bir tahmin değildir.
"""

import argparse
import os

import numpy as np
import pandas as pd

from karadeniz.data import fully_valid, load_sla, time_axes
from karadeniz.sst import load_sst, nearest_cells
from karadeniz.trend import design

HORIZONS = (1, 3, 6, 12)

ap = argparse.ArgumentParser()
ap.add_argument("--nc", default="data/yeni_altimetri_verisi.nc", help="altimetri NetCDF dosyası")
ap.add_argument("--sst", default="data/sst", help="SST_Detayli*.xlsx dosyalarının klasörü")
ap.add_argument("--train-end", type=int, default=2015, help="eğitimdeki son yıl")
ap.add_argument("--out", default="results")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

da = load_sla(a.nc)
tyear, months = time_axes(da)
n = int((np.floor(tyear) <= a.train_end).sum())
T = len(tyear)
full = fully_valid(da)
LON, LAT = np.meshgrid(da.longitude.values, da.latitude.values)
time, slat, slon, S = load_sst(a.sst)
S = S[time.get_indexer(pd.DatetimeIndex(da.time.values).to_period("M").to_timestamp())]
index, near = nearest_cells(slat, slon, LAT[full], LON[full])
Y, S = da.values[:, full][:, near], S[:, index[near]]
w = np.cos(np.deg2rad(LAT[full][near]))
print(f"Ortak hücre: {near.sum()}, SST'si olmayan: {(~near).sum()}")

X = design(tyear, months)


def anomaly(M):
    return M - X @ np.linalg.lstsq(X[:n], M[:n], rcond=None)[0]


def lag(M):
    return np.vstack([np.zeros((1, M.shape[1])), M[:-1]])


R, Q = anomaly(Y), anomaly(S)
Qb = np.repeat(np.average(Q, axis=1, weights=w)[:, None], R.shape[1], 1)


def forecast(features, h):
    """Her hücrede en küçük kareler; test aylarının kalıntı tahmini."""
    t = np.arange(1, n - h)
    A = np.stack([f[t] for f in features], -1).transpose(1, 0, 2)
    At = A.transpose(0, 2, 1)
    C = np.linalg.solve(At @ A, At @ R[t + h].T[..., None])[..., 0]
    o = np.arange(n, T) - h
    return sum(f[o] * C[:, k] for k, f in enumerate(features))


def bootstrap(e0, e1, block=12, reps=2000):
    """RMSE azalmasının (%) 12 aylık blok bootstrap ile %95 aralığı."""
    rng = np.random.default_rng(0)
    m = len(e0)
    i = (rng.integers(0, m, (reps, m // block + 1))[..., None] + np.arange(block)).reshape(reps, -1)[:, :m] % m
    return np.percentile(100 * (1 - np.sqrt(e1[i].mean(1) / e0[i].mean(1))), [2.5, 97.5])


rows = []
for h in HORIZONS:
    ahead = np.vstack([Q[h:], np.zeros((h, Q.shape[1]))])
    ar2 = [R, lag(R)]
    preds = {
        "AR2": forecast(ar2, h),
        "AR2 + yerel SST": forecast([*ar2, Q, lag(Q)], h),
        "AR2 + havza SST": forecast([*ar2, Qb], h),
        "AR2 + gelecek SST (üst sınır)": forecast([*ar2, ahead], h),
    }
    err = {k: ((R[n:] - p) ** 2).mean(1) for k, p in preds.items()}
    for k, e in err.items():
        lo, hi = bootstrap(err["AR2"], e)
        gain = 100 * (1 - np.sqrt(e.mean() / err["AR2"].mean()))
        rows.append(
            dict(ufuk_ay=h, model=k, rmse_cm=100 * np.sqrt(e.mean()), kazanc_yuzde=gain, alt95=lo, ust95=hi),
        )
tab = pd.DataFrame(rows).round(2)
tab.to_csv(f"{a.out}/sst_forecast_test.csv", index=False)
print(tab.to_string(index=False))
