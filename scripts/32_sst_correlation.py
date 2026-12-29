"""Yüzey sıcaklığı (OISST) ile deniz seviyesi arasındaki ilişki: havza ortalaması ve 0,25° harita."""

import argparse
import os
from glob import glob

import matplotlib
import numpy as np
import pandas as pd
import xarray as xr

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from karadeniz.data import fully_valid, load_sla
from karadeniz.drivers import black_sea_mask, corr_ci
from karadeniz.trend import design

ap = argparse.ArgumentParser()
ap.add_argument("--nc", default="data/yeni_altimetri_verisi.nc", help="altimetri NetCDF dosyası")
ap.add_argument("--oisst", default="data/oisst_v21", help="yıllık günlük OISST dosyalarının klasörü")
ap.add_argument("--out", default="results")
ap.add_argument("--min-cells", type=int, default=4, help="0,25° hücre başına en az altimetri hücresi")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

months = []
for f in sorted(glob(f"{a.oisst}/*.nc")):
    d = xr.open_dataset(f)
    v = next(k for k in d.data_vars if "sst" in k.lower())
    x = d[v].squeeze(drop=True)
    names = {k: "latitude" if "lat" in k else "longitude" for k in x.dims if "lat" in k or "lon" in k}
    months.append(x.rename({k: n for k, n in names.items() if k != n}).resample(time="MS").mean().load())
sst = xr.concat(months, "time").sortby("time")
da = load_sla(a.nc)
common = pd.DatetimeIndex(da.time.values).intersection(pd.DatetimeIndex(sst.time.values))
da, sst = da.sel(time=common), sst.sel(time=common)

LON, LAT = np.meshgrid(da.longitude.values, da.latitude.values)
use = fully_valid(da) & black_sea_mask(LAT, LON)
i, j = np.floor((LAT - 41) * 4).astype(int), np.floor((LON - 27) * 4).astype(int)
cells, S, Q = [], [], []
for key in np.unique((i * 1000 + j)[use]):
    m = use & (i * 1000 + j == key)
    y, x = 41.125 + key // 1000 / 4, 27.125 + key % 1000 / 4
    q = sst.sel(latitude=y, longitude=x, method="nearest")
    if m.sum() < a.min_cells or q.isnull().any() or max(abs(float(q.latitude) - y), abs(float(q.longitude) - x)) > 0.13:
        continue
    cells.append((y, x))
    S.append(100 * da.values[:, m].mean(1))
    Q.append(q.values)
P, S, Q = np.array(cells), np.array(S).T, np.array(Q).T
X = design((common.year + (common.month - 1) / 12).to_numpy(), common.month)


def res(Y):
    return Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]


w = np.cos(np.deg2rad(P[:, 0]))
r, lo, hi = corr_ci(res(Q), res(S))
b = corr_ci(res((Q * w).sum(1) / w.sum()), res((S * w).sum(1) / w.sum()))
pd.DataFrame({"lat": P[:, 0], "lon": P[:, 1], "r": r.round(3), "anlamli": (lo > 0) | (hi < 0)}).to_csv(
    f"{a.out}/sst_correlation_cells.csv", index=False
)
print(f"{common[0]:%Y-%m} - {common[-1]:%Y-%m}, {len(P)} hücre")
print(f"havza r = {b[0]:.2f} [{b[1]:.2f}, {b[2]:.2f}]")
print(f"hücreler: {r.min():.2f} ile {r.max():.2f}, anlamlı oran {((lo > 0) | (hi < 0)).mean():.0%}")

fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
sc = ax.scatter(P[:, 1], P[:, 0], c=r, s=60, marker="s", cmap="RdBu_r", vmin=-0.5, vmax=0.5)
ns = (lo <= 0) & (hi >= 0)
ax.scatter(P[ns, 1], P[ns, 0], s=4, c="k", label="%95 düzeyinde anlamlı değil")
ax.legend(loc="upper right")
ax.set(aspect=1.39, xlabel="Boylam (°D)", ylabel="Enlem (°K)")
fig.colorbar(sc, ax=ax, label="Korelasyon (r)", shrink=0.8)
fig.savefig(f"{a.out}/sst_correlation_map.png", dpi=180)
