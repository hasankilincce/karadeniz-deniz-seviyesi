"""Bölgesel trend + AR(1) düzeltmeli hata ve bölge çiftleri için FARK SERİSİ testi."""
import argparse, os, itertools
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from utils import *

ap = argparse.ArgumentParser()
ap.add_argument("--nc", required=True)
ap.add_argument("--out", default="out")
ap.add_argument("--radius-km", type=float, default=50, help="kıyı noktaları için yarıçap")
ap.add_argument("--min-cells", type=int, default=10)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

da = load_sla(a.nc)
tyear, months = time_axes(da)
LON, LAT = np.meshgrid(da.longitude.values, da.latitude.values)

masks = {}
for k, (la, lo) in POINTS.items():
    masks[k] = haversine_km(LAT, LON, la, lo) <= a.radius_km
for k, (la0, la1, lo0, lo1) in BOXES.items():
    masks[k] = (LAT >= la0) & (LAT <= la1) & (LON >= lo0) & (LON <= lo1)

series, rows = {}, []
for k, m in masks.items():
    s, n = weighted_mean_series(da, m)
    series[k] = s
    if n < a.min_cells:
        print(f"UYARI: {k} yalnızca {n} deniz hücresi içeriyor (hata payı güvenilmez olabilir)")
    if n == 0:
        print(f"UYARI: {k} icin deniz hucresi yok, atlandi (yaricapi artirin)"); continue
    r = trend_ar1(s, tyear, months)
    rows.append(dict(bolge=k, hucre=n, trend_mm_yil=r["slope"][0], se=r["se"][0], ci95=r["ci"][0],
                     lag1_ac=r["r1"][0], n_eff=r["neff"][0]))
tab = pd.DataFrame(rows).round(2)
tab.to_csv(f"{a.out}/regions_trend.csv", index=False)
print(tab.to_string(index=False))

# Çift karşılaştırmaları: fark serisinin trendi
drows = []
for x, y in itertools.combinations([k for k in POINTS if k in series and not np.isnan(series[k]).any()], 2):
    r = trend_ar1(series[x] - series[y], tyear, months)
    d, ci = r["slope"][0], r["ci"][0]
    drows.append(dict(cift=f"{x} - {y}", fark_mm_yil=d, ci95=ci, sonuc="anlamli fark" if abs(d) > ci else "anlamli fark yok"))
dt = pd.DataFrame(drows).round(2)
dt.to_csv(f"{a.out}/regions_pairwise.csv", index=False)
print("\nFark serisi testi (otokorelasyon düzeltmeli):\n" + dt.to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(tab.bolge, tab.trend_mm_yil, xerr=tab.ci95, capsize=3, color="#5b7db1")
ax.axvline(0, c="k", lw=.8); ax.set_xlabel("Trend (mm/yıl), ±%95 aralık"); ax.invert_yaxis()
fig.savefig(f"{a.out}/regions_trend.png", dpi=180, bbox_inches="tight")
