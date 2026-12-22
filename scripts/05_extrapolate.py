"""
Uzak yıllar (2030/2050/2100): YALNIZCA Karadeniz verisi. Doğrusal trendin belirsizlik aralığıyla uzatılması.
Bu bir TAHMİN DEĞİL, 'trend aynı hızla sürerse' senaryosudur (hızlanma/yavaşlama verinin içinde yok).
Çıktı: 2026 sonuna göre artış (cm) = hız * (yıl - 2026,3) ; aralık = hız belirsizliği * süre.
Duyarlılık: raporda dönem seçimine bağlı hız aralığı 1,7-3,6 mm/yıl; bu aralık da ayrıca verilir.
"""

import argparse
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from karadeniz.data import fully_valid, load_sla, time_axes
from karadeniz.regions import region_masks, weighted_mean_series
from karadeniz.trend import trend_ar1

ap = argparse.ArgumentParser()
ap.add_argument("--nc", default="data/yeni_altimetri_verisi.nc", help="altimetri NetCDF dosyası")
ap.add_argument("--out", default="results")
ap.add_argument("--years", type=int, nargs="+", default=[2030, 2050, 2100])
ap.add_argument("--radius-km", type=float, default=50)
ap.add_argument("--rate-low", type=float, default=1.7)
ap.add_argument("--rate-high", type=float, default=3.6)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

da = load_sla(a.nc)
tyear, months = time_axes(da)
t_end = tyear[-1] + 1 / 12
LON, LAT = np.meshgrid(da.longitude.values, da.latitude.values)
H, W = LAT.shape
masks = region_masks(LAT, LON, a.radius_km, basin="Tum havza")

rows = []
for name, m in masks.items():
    s, n = weighted_mean_series(da, m)
    if n == 0:
        continue
    r = trend_ar1(s, tyear, months)
    sl, ci = r["slope"][0], r["ci"][0]
    for y in a.years:
        d = y - t_end
        rows.append(
            dict(
                bolge=name,
                yil=y,
                hiz_mm_yil=sl,
                hiz_ci95=ci,
                artis_cm=sl * d / 10,
                aralik_alt_cm=(sl - ci) * d / 10,
                aralik_ust_cm=(sl + ci) * d / 10,
                duyarlilik_alt_cm=a.rate_low * d / 10,
                duyarlilik_ust_cm=a.rate_high * d / 10,
            )
        )
tab = pd.DataFrame(rows).round(1)
tab.to_csv(f"{a.out}/extrapolation_regions.csv", index=False)
print(f"Kayıt sonu: {t_end:.2f}")
print(tab[tab.bolge == "Tum havza"].drop(columns="bolge").to_string(index=False))
print(
    "\nBölge tablosu (2050, 2100):\n",
    tab[tab.yil.isin([2050, 2100])][
        ["bolge", "yil", "hiz_mm_yil", "artis_cm", "aralik_alt_cm", "aralik_ust_cm"]
    ].to_string(index=False),
)

# hücre bazlı harita (merkezi tahmin)
full = fully_valid(da)
Y = da.values.reshape(len(tyear), -1)[:, full.ravel()]
r = trend_ar1(Y, tyear, months)
fig, axs = plt.subplots(1, len(a.years), figsize=(5.2 * len(a.years), 3.8), squeeze=False)
vmax = max(np.nanmax(r["slope"]) * (y - t_end) / 10 for y in a.years)
for j, y in enumerate(a.years):
    g = np.full(H * W, np.nan)
    g[full.ravel()] = r["slope"] * (y - t_end) / 10
    mm = axs[0, j].pcolormesh(
        da.longitude.values, da.latitude.values, g.reshape(H, W), cmap="YlOrRd", vmin=0, vmax=vmax, shading="nearest"
    )
    axs[0, j].set_title(f"{y}: artış (cm), trend sürerse")
    axs[0, j].set_aspect(1 / np.cos(np.deg2rad(44)))
fig.colorbar(mm, ax=axs, shrink=0.8, label="cm (2026 sonuna göre)")
fig.savefig(f"{a.out}/extrapolation_maps.png", dpi=150, bbox_inches="tight")
