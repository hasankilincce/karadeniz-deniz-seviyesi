"""AR(2)'ye son iki ayın rüzgâr gerilmesi ve su akıları eklenince tahmin iyileşiyor mu?"""

import argparse
import os

import numpy as np
import pandas as pd
import xarray as xr

from karadeniz.data import fully_valid, load_sla, time_axes
from karadeniz.drivers import FLOWS, load_water
from karadeniz.forecast import HORIZONS, ar_predict, block_bootstrap, fit_base

ap = argparse.ArgumentParser()
ap.add_argument("--nc", default="data/yeni_altimetri_verisi.nc", help="altimetri NetCDF dosyası")
ap.add_argument("--drivers", default="data/karadeniz_veri", help="30_fetch_drivers.py çıktı klasörü")
ap.add_argument("--out", default="results")
ap.add_argument("--test-start", default="2016-01-01")
ap.add_argument("--ridge", type=float, default=0.02)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

BOXES = {"guneybati": (41.1, 42.2, 28, 30.5), "bati": (42, 45.2, 28, 34), "dogu": (41, 45, 34, 42)}
water = load_water(f"{a.drivers}/su_dengesi.csv")
wind = xr.open_dataset(f"{a.drivers}/ruzgar_aylik.nc")
da = load_sla(a.nc)
da = da.sel(time=slice(None, min(water.index[-1], pd.Timestamp(wind.time.values[-1]))))
t = pd.DatetimeIndex(da.time.values)
Y = 100 * da.values[:, fully_valid(da)]
tyear, months = time_axes(da)

B = {c: water[c].reindex(t).interpolate().to_numpy() for c in FLOWS}
for box, (a0, a1, o0, o1) in BOXES.items():
    part = wind.sel(time=t, latitude=slice(a0, a1), longitude=slice(o0, o1)).mean(("latitude", "longitude"))
    B |= {f"{box}_{v}": part[v].to_numpy().astype(float) for v in wind.data_vars}
winds = [k for k in B if k not in FLOWS]

n0 = int((t < a.test_start).sum())
target = np.arange(n0, len(t))
R = Y - fit_base(Y, tyear, months, n0)
P = {}
for k, x in B.items():
    r = (x[:, None] - fit_base(x[:, None], tyear, months, n0, trend=False))[:, 0]
    P[k] = r / r[:n0].std()


def predict(cols, h):
    """Her hücre için ayrı ridge; ceza yalnızca eklenen değişkenlere uygulanır. Hedefler eğitim döneminde kalır."""
    lagged = np.stack([np.r_[np.zeros(k), P[c][: len(t) - k]] for c in cols for k in (0, 1)], -1)
    s, o = np.arange(1, n0 - h), target - h
    F, y = lagged[s], R[s + h]
    out = np.empty((len(o), R.shape[1]))
    penalty = np.diag([0.0, 0.0] + [a.ridge * len(s)] * F.shape[1])
    for i in range(R.shape[1]):
        X = np.column_stack([R[s, i], R[s - 1, i], F])
        c = np.linalg.solve(X.T @ X + penalty, X.T @ y[:, i])
        out[:, i] = np.column_stack([R[o, i], R[o - 1, i], lagged[o]]) @ c
    return out


rows = []
for h in HORIZONS:
    ref = ((R[target] - ar_predict(R, target - h, n0, h)) ** 2).mean(1)
    rows.append((h, "AR2", np.sqrt(ref.mean()), 0.0, 0.0, 0.0))
    for name, cols in {"su": FLOWS, "ruzgar": winds, "ruzgar+su": winds + FLOWS}.items():
        e = ((R[target] - predict(cols, h)) ** 2).mean(1)
        rows.append((h, f"AR2+{name}", np.sqrt(e.mean()), *block_bootstrap(ref, e)))
tab = pd.DataFrame(rows, columns=["ufuk_ay", "model", "rmse_cm", "kazanc_yuzde", "alt95", "ust95"]).round(2)
tab.to_csv(f"{a.out}/driver_forecast.csv", index=False)
print(f"test {t[n0]:%Y-%m} - {t[-1]:%Y-%m}\n" + tab.to_string(index=False))
