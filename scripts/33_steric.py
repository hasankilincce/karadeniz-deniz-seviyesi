"""Isınma ve tuzlanmanın deniz seviyesine etkisi: reanaliz profilinden yıllık sterik yükseklik."""

import argparse
import os

import numpy as np
import pandas as pd
import xarray as xr

from karadeniz.drivers import steric_heights

ap = argparse.ArgumentParser()
ap.add_argument("--drivers", default="data/karadeniz_veri", help="30_fetch_drivers.py çıktı klasörü")
ap.add_argument("--out", default="results")
ap.add_argument("--depths", type=float, nargs="+", default=[100, 200, 500])
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

ds = xr.open_dataset(f"{a.drivers}/derin_yillik.nc")
rows, series = [], []
for depth in a.depths:
    h = steric_heights(ds, depth)
    series.append(h.assign(derinlik_m=depth))
    t = h.index.to_numpy(float) - h.index.to_numpy(float).mean()
    for k, y in h.items():
        c = np.polyfit(t, y, 1)
        e = y.to_numpy() - np.polyval(c, t)
        r1 = max(0.0, np.corrcoef(e[1:], e[:-1])[0, 1])
        neff = len(t) * (1 - r1) / (1 + r1)
        rows.append((depth, k, c[0], 2.05 * np.sqrt((e**2).sum() / max(neff - 2, 2) / (t**2).sum())))
tab = pd.DataFrame(rows, columns=["derinlik_m", "bilesen", "trend_mm_yil", "ci95"]).round(2)
tab.to_csv(f"{a.out}/steric_trend.csv", index=False)
pd.concat(series).round(2).to_csv(f"{a.out}/steric_annual.csv", index_label="yil")
print(tab.to_string(index=False))
