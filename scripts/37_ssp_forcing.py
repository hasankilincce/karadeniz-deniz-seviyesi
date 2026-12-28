"""SSP iklim zorlamasıyla 2100: IPCC deniz seviyesi tahminlerini kullanmayan yarı deneysel kontrol modeli.

Yıllık deniz seviyesi (1993-2024) dört biçimden birine bağlanır; katsayı 2100'e taşınır:
  hiz~sicaklik    yükselme hızı, zorlamadan iki katmanlı enerji dengesiyle hesaplanan küresel ısınmayla orantılı
  hiz~zorlama     yükselme hızı, zorlamanın kendisiyle orantılı
  seviye~zorlama  seviye, zorlamayla orantılı
  dogrusal        senaryodan bağımsız düz trend
"""

import argparse
import os

import numpy as np
import pandas as pd

from karadeniz.data import load_sla
from karadeniz.drivers import FLOWS, annual_table, basin_sla, load_water, warming

ap = argparse.ArgumentParser()
ap.add_argument("--nc", default="data/yeni_altimetri_verisi.nc", help="altimetri NetCDF dosyası")
ap.add_argument("--drivers", default="data/karadeniz_veri", help="30_fetch_drivers.py çıktı klasörü")
ap.add_argument("--ssp", default="data/blacksea_ml_basin_monthly_summary_1980_2100.parquet")
ap.add_argument("--out", default="results")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

W = annual_table(basin_sla(load_sla(a.nc)), load_water(f"{a.drivers}/su_dengesi.csv"))
year = W.index.to_numpy()
D = pd.read_parquet(a.ssp, columns=["scenario", "year", "erf_total_wm2"]).groupby(["scenario", "year"]).mean()
forcing = D.erf_total_wm2.unstack("scenario")
T = forcing.apply(lambda f: pd.Series(warming(f.to_numpy(float)), f.index))
line = forcing * 0 + forcing.index.to_numpy(float)[:, None]
SHAPES = {
    "hiz~sicaklik": T.cumsum(),
    "hiz~zorlama": forcing.cumsum(),
    "seviye~zorlama": forcing,
    "dogrusal": line,
}

rows, skill = [], []
for water, flows in {"yok": [], "nehir+yagis": FLOWS[:2], "uc_akim": FLOWS}.items():
    for shape, P in SHAPES.items():
        P = P - P.loc[1995:2014].mean()
        y = W.SLA.to_numpy()
        X = np.column_stack([np.ones(len(y)), P.loc[year, "ssp245"], W[flows]])
        c = np.linalg.lstsq(X, y, rcond=None)[0]
        e = y - X @ c
        se = np.sqrt(e @ e / (len(y) - X.shape[1]) * np.linalg.inv(X.T @ X)[1, 1])
        miss = np.empty(len(y))
        for f in range(year[0], year[-1] + 1, 4):
            m = (year >= f) & (year < f + 4)
            miss[m] = y[m] - X[m] @ np.linalg.lstsq(X[~m], y[~m], rcond=None)[0]
        skill.append((water, shape, np.sqrt((miss**2).mean()) / 10))
        for sc in P:
            for target in (2030, 2040, 2050, 2100):
                k = P.loc[target, sc] / 10
                rows.append((water, shape, sc, target, c[1] * k, *sorted((c[1] + s * 2.05 * se) * k for s in (-1, 1))))
tab = pd.DataFrame(rows, columns=["ayiklanan", "bicim", "senaryo", "yil", "orta_cm", "alt95", "ust95"]).round(1)
tab.to_csv(f"{a.out}/ssp_forcing.csv", index=False)
err = pd.DataFrame(skill, columns=["ayiklanan", "bicim", "gorulmeyen_yil_rmse_cm"]).round(2)
err.to_csv(f"{a.out}/ssp_forcing_skill.csv", index=False)
print(tab[tab.yil == 2100].to_string(index=False), "\n", err.to_string(index=False))
