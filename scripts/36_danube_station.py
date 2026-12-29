"""Reanalizdeki Tuna debisi, Ceatal Izmail istasyonunun (GRDC 6742900) ölçümüyle uyuşuyor mu, sonuçları değiştiriyor mu?"""

import argparse
import os

import numpy as np
import pandas as pd

from karadeniz.data import load_sla
from karadeniz.drivers import (
    FLOWS,
    annual_table,
    anomaly,
    basin_sla,
    corr_ci,
    corrected_trend,
    load_grdc,
    load_water,
    mm_per_discharge,
    out_of_sample_r2,
)

ap = argparse.ArgumentParser()
ap.add_argument("--nc", default="data/yeni_altimetri_verisi.nc", help="altimetri NetCDF dosyası")
ap.add_argument("--drivers", default="data/karadeniz_veri", help="30_fetch_drivers.py çıktı klasörü")
ap.add_argument("--grdc", default="data/6742900_Q_Month.txt", help="GRDC aylık debi dosyası")
ap.add_argument("--out", default="results")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

sla = basin_sla(load_sla(a.nc))
path = f"{a.drivers}/su_dengesi.csv"
water = load_water(path)
station = load_grdc(a.grdc).reindex(water.index)
rows = []


def add(name, model, measured):
    rows.append((name, model, measured))


both = pd.concat([station, water.tuna], axis=1, keys=["o", "r"]).dropna()
add("ortak_ay", len(both), len(both))
add("ortalama_m3s", both.r.mean(), both.o.mean())
add("reanaliz_istasyon_r", both.corr().iloc[0, 1], np.nan)
add("reanaliz_istasyon_r_mevsimsiz", both.apply(anomaly).corr().iloc[0, 1], np.nan)
# Aynı aylar üzerinden deniz seviyesiyle ilişki
z = pd.concat([both.apply(anomaly), anomaly(sla[both.index])], axis=1).to_numpy()
for i, name in enumerate(("r", "alt95", "ust95")):
    add(f"sla_{name}", corr_ci(z[:, 1], z[:, 2])[i], corr_ci(z[:, 0], z[:, 2])[i])

# İstasyonun ölçtüğü aylarda reanalizin Tuna payı ölçümle değiştirilir
fixed = water.copy()
fixed["nehir"] += (station.fillna(water.tuna) - water.tuna) * mm_per_discharge(path)
for name, cols in {"nehir+yagis": FLOWS[:2], "uc_akim": FLOWS}.items():
    add(f"aciklanan_{name}", *(out_of_sample_r2(sla, w, cols) for w in (water, fixed)))
    b, se = zip(*(corrected_trend(annual_table(sla, w), cols)[:2] for w in (water, fixed)))
    add(f"trend_{name}", *b)
    add(f"trend_ci95_{name}", *(2.05 * s for s in se))
tab = pd.DataFrame(rows, columns=["olcut", "reanaliz", "istasyon"]).round(3)
tab.to_csv(f"{a.out}/danube_station.csv", index=False)
print(tab.to_string(index=False))
