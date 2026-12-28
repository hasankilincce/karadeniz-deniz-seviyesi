"""Nehir, yağış ve buharlaşma deniz seviyesindeki oynamanın ne kadarını açıklıyor?"""

import argparse
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from karadeniz.data import load_sla
from karadeniz.drivers import FLOWS, annual_table, anomaly, basin_sla, corr_ci, corrected_trend, load_water

ap = argparse.ArgumentParser()
ap.add_argument("--nc", default="data/yeni_altimetri_verisi.nc", help="altimetri NetCDF dosyası")
ap.add_argument("--drivers", default="data/karadeniz_veri", help="30_fetch_drivers.py çıktı klasörü")
ap.add_argument("--out", default="results")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

sla = basin_sla(load_sla(a.nc))
water = load_water(f"{a.drivers}/su_dengesi.csv")
D = pd.concat([sla, water], axis=1).loc[: water.index[-1]]
Z = D.apply(anomaly)

rows = []
for c in water:
    for k in range(13):
        q = pd.concat([Z[c].shift(k), Z.SLA], axis=1).dropna().to_numpy()
        rows.append((c, k, *corr_ci(q[:, 0], q[:, 1])))
lag = pd.DataFrame(rows, columns=["degisken", "gecikme_ay", "r", "alt95", "ust95"])
lag.round(3).to_csv(f"{a.out}/water_correlation.csv", index=False)
print(lag[lag.gecikme_ay <= 2].round(2).to_string(index=False))

# Açıklanan oran: 0-3 ay önceki akılar, dörder yıllık dışarıda bırakılan dönemlerde
rows = []
for name, cols in {**{c: [c] for c in FLOWS}, "nehir+yagis+buhar": FLOWS}.items():
    Q = pd.concat([Z.SLA] + [Z[c].shift(k) for c in cols for k in range(4)], axis=1).dropna()
    y, X, year = Q.iloc[:, 0].to_numpy(), Q.iloc[:, 1:].to_numpy(), Q.index.year
    p = np.zeros(len(y))
    for f in range(year.min(), year.max() + 1, 4):
        m = (year >= f) & (year < f + 4)
        p[m] = X[m] @ np.linalg.lstsq(X[~m], y[~m], rcond=None)[0]
    rows.append((name, 1 - ((y - p) ** 2).sum() / (y**2).sum()))
r2 = pd.DataFrame(rows, columns=["degiskenler", "capraz_r2"])
r2.round(3).to_csv(f"{a.out}/water_explained.csv", index=False)
print("\nGörülmeyen dönemlerde açıklanan oran\n" + r2.round(2).to_string(index=False))

W = annual_table(sla, water)
rows = []
for name, cols in {"yok": [], "nehir+yagis": FLOWS[:2], "nehir+yagis+buhar": FLOWS}.items():
    b, se, s = corrected_trend(W, cols)
    rows.append((name, b, 2.05 * se, s / 10))
tr = pd.DataFrame(rows, columns=["ayiklanan", "trend_mm_yil", "ci95", "kalinti_cm"])
tr.round(2).to_csv(f"{a.out}/water_corrected_trend.csv", index=False)
print("\nSu etkisi ayıklanmış trend\n" + tr.round(2).to_string(index=False))

total = 12 * (W.nehir + W.yagis)
fig, ax = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True, layout="constrained")
ax[0].bar(W.index, total, color=np.where(total > 0, "#12687F", "#C98B62"))
ax[0].set_ylabel("Nehir + yağış\n(ort. farkı, mm/yıl)")
ax[1].plot(W.index, (W.SLA - W.SLA.mean()) / 10, "o-", color="#B14A12")
ax[1].set_ylabel("Deniz seviyesi\n(ort. farkı, cm)")
for x in ax:
    x.axhline(0, c="k", lw=0.8)
fig.savefig(f"{a.out}/water_balance.png", dpi=180)
