"""Hücre bazlı trend haritası (mm/yıl), AR(1) düzeltmeli hata payı ve anlamlılık noktalaması."""

import argparse
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from karadeniz.data import fully_valid, load_sla, time_axes
from karadeniz.regions import weighted_mean_series
from karadeniz.trend import trend_ar1

ap = argparse.ArgumentParser()
ap.add_argument("--nc", default="data/yeni_altimetri_verisi.nc", help="altimetri NetCDF dosyası")
ap.add_argument("--out", default="results")
ap.add_argument("--no-seasonal", action="store_true", help="mevsim harmoniklerini regresyondan çıkar")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

da = load_sla(a.nc)
tyear, months = time_axes(da)
T, H, W = da.shape
full = fully_valid(da)
print(
    f"Izgara {H}x{W}, deniz hücresi (tüm aylarda geçerli): {full.sum()}, toplam geçerli-herhangi: {int(da.notnull().any('time').sum())}"
)

# Kontrol: havza ortalaması serisi (raporda +2,17 ± 0,9 mm/yıl)
ser, n = weighted_mean_series(da, np.ones((H, W), bool))
for s in (False, True):
    r = trend_ar1(ser, tyear, months, seasonal=s)
    print(
        f"Havza ortalaması (mevsim harmonikli={s}): {r['slope'][0]:+.2f} ± {r['se'][0]:.2f} mm/yıl, n_eff={r['neff'][0]:.0f}"
    )

Y = da.values.reshape(T, -1)[:, full.ravel()]
r = trend_ar1(Y, tyear, months, seasonal=not a.no_seasonal)


def put(v):
    g = np.full(H * W, np.nan)
    g[full.ravel()] = v
    return g.reshape(H, W)


slope, se, ci = put(r["slope"]), put(r["se"]), put(r["ci"])
sig = np.abs(slope) > ci

lat, lon = da.latitude.values, da.longitude.values
LON, LAT = np.meshgrid(lon, lat)
ok = full
pd.DataFrame(
    dict(lat=LAT[ok], lon=LON[ok], slope_mm_yr=slope[ok], se_mm_yr=se[ok], ci95_mm_yr=ci[ok], significant=sig[ok])
).to_csv(f"{a.out}/trend_map_cells.csv", index=False)
print(
    f"Hücre trendi: ort {np.nanmean(slope):+.2f}, min {np.nanmin(slope):+.2f}, max {np.nanmax(slope):+.2f} mm/yıl; "
    f"anlamlı hücre oranı %{100 * sig[ok].mean():.0f}"
)

fig, ax = plt.subplots(figsize=(11, 5.2))
vmin, vmax = np.nanpercentile(slope, [2, 98])
m = ax.pcolormesh(lon, lat, np.ma.masked_invalid(slope), cmap="RdYlBu_r", vmin=vmin, vmax=vmax, shading="nearest")
ns = ok & ~sig
ax.scatter(LON[ns][::2], LAT[ns][::2], s=1.5, c="k", alpha=0.6, label="95% düzeyinde anlamlı değil")
try:
    ax.set_facecolor("#e9e4d8")
except Exception:
    pass
ax.set_aspect(1 / np.cos(np.deg2rad(44)))
ax.set_xlabel("Boylam (°D)")
ax.set_ylabel("Enlem (°K)")
ax.set_title("Karadeniz deniz seviyesi trendi, 1993–2026 (mm/yıl)")
ax.legend(loc="lower left", markerscale=6)
fig.colorbar(m, ax=ax, label="mm/yıl", shrink=0.8)
fig.savefig(f"{a.out}/trend_map.png", dpi=180, bbox_inches="tight")
print("Yazıldı:", a.out)
