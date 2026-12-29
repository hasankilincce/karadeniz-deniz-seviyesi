"""Bağımsız denetim: GRACE su kütlesi, kıyı istasyonu ve dönemlere göre genleşme/tuzlanma."""

import argparse
import os

import matplotlib
import numpy as np
import pandas as pd
import xarray as xr

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import binary_erosion

from karadeniz.data import fully_valid, load_sla
from karadeniz.drivers import anomaly, basin_sla, black_sea_mask, corr_ci, monthly_trend, steric_heights, topex_a_drift

ap = argparse.ArgumentParser()
ap.add_argument("--nc", default="data/yeni_altimetri_verisi.nc", help="altimetri NetCDF dosyası")
ap.add_argument("--drivers", default="data/karadeniz_veri", help="30_fetch_drivers.py çıktı klasörü")
ap.add_argument("--grace", default="data/HUST-Mascon-V01_200204-202512.nc")
ap.add_argument("--gauges", default="data/SLSAOv3.nc")
ap.add_argument("--out", default="results")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

da = load_sla(a.nc)
raw = 10 * basin_sla(da)  # mm
sla = raw - topex_a_drift(raw.index)
LON, LAT = np.meshgrid(da.longitude.values, da.latitude.values)
sea = fully_valid(da) & black_sea_mask(LAT, LON)
rows = []

g = xr.open_dataset(a.grace).lwe_thickness.sel(lat=slice(40.5, 47.5), lon=slice(27, 42.5)).load() * 10
share = np.zeros((g.lat.size, g.lon.size))
for i, y in enumerate(g.lat.values):
    for j, x in enumerate(g.lon.values):
        box = (abs(LAT - y) < 0.25) & (abs(LON - x) < 0.25)
        share[i, j] = sea[box].mean() if box.any() else 0
core = binary_erosion(share > 0.9)  # kıyıdan en az bir hücre içeride: karadaki su sızıntısını azaltır
core = core if core.any() else share > 0
w = np.cos(np.deg2rad(g.lat.values))[:, None] * core
mass = pd.Series((g.values * w).sum((1, 2)) / w.sum(), pd.DatetimeIndex(g.time.values).to_period("M").to_timestamp())
mass = mass[~mass.index.duplicated()]
both = pd.concat([sla, mass], axis=1, keys=["uydu", "grace"]).dropna()
r = corr_ci(anomaly(both.grace).to_numpy(), anomaly(both.uydu).to_numpy())
rows.append(("GRACE-uydu aylik r", f"{both.index[0]:%Y-%m}", f"{both.index[-1]:%Y-%m}", r[0], r[1], r[2]))
for name, s in both.items():
    b, ci = monthly_trend(s)
    rows.append((f"{name} trend mm/yil", f"{both.index[0]:%Y-%m}", f"{both.index[-1]:%Y-%m}", b, b - ci, b + ci))

s = xr.open_dataset(a.gauges)
yearly = pd.DataFrame(da.values.reshape(len(sla), -1) * 1000, sla.index)
for i in np.flatnonzero((s.lat > 40.9) & (s.lat < 47.3) & (s.lon > 27.4) & (s.lon < 42)):
    lat, lon = float(s.lat[i]), float(s.lon[i])
    near = int(np.argmin(np.where(sea, (LAT - lat) ** 2 + (np.cos(np.deg2rad(lat)) * (LON - lon)) ** 2, np.inf)))
    gauge = pd.Series((s.TG - s.IB).values[:, i], s.year.values.astype(int))
    local = yearly[near].groupby(yearly.index.year).mean()
    D = pd.concat([gauge, local], axis=1).dropna()
    D = D.apply(lambda c: c - np.polyval(np.polyfit(D.index, c, 1), D.index))
    r = corr_ci(D.iloc[:, 0].to_numpy(), D.iloc[:, 1].to_numpy())
    rows.append((f"PSMSL {int(s.ID[i])} - uydu yillik r", D.index[0], D.index[-1], *r))

P = xr.open_dataset(f"{a.drivers}/derin_yillik.nc")
for depth in (200, 500):
    h = steric_heights(P, depth)
    for y0, y1 in ((1993, 2002), (2003, 2023), (1993, 2024)):
        for k in h:
            v = h.loc[y0:y1, k]
            t = v.index.to_numpy(float) - v.index.to_numpy(float).mean()
            b = np.polyfit(t, v, 1)
            e = v.to_numpy() - np.polyval(b, t)
            r1 = max(0.0, np.corrcoef(e[1:], e[:-1])[0, 1])
            free = max(len(t) * (1 - r1) / (1 + r1) - 2, 2)
            ci = 2.05 * np.sqrt((e**2).sum() / free / (t**2).sum())
            rows.append((f"{k} {depth} m trend mm/yil", y0, y1, b[0], b[0] - ci, b[0] + ci))
tab = pd.DataFrame(rows, columns=["olcut", "ilk", "son", "deger", "alt95", "ust95"]).round(2)
tab.to_csv(f"{a.out}/validation.csv", index=False)
print(tab.to_string(index=False))

fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
for name, color, label in (("uydu", "#0E2B3C", "Uydu altimetrisi"), ("grace", "#B14A12", "GRACE su kütlesi")):
    line = (anomaly(both[name]) / 10).asfreq("MS")  # GRACE'in eksik aylarında çizgi kopar
    ax.plot(line.index, line, color=color, lw=1.3, label=label)
ax.axhline(0, color="#9DB2BC", lw=0.8)
ax.set(ylabel="Mevsim ve trend dışı fark (cm)")
ax.legend(frameon=False, loc="upper right", ncols=2)
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(f"{a.out}/grace_altimetry.png", dpi=170)
