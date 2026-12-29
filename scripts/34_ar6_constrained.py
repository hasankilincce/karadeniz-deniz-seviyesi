"""2030-2100: IPCC AR6 örneklerini, su etkisi ayıklanmış uydu trendine uygunluklarına göre ağırlıklandırır.

Her AR6 örneğinin 2004,5 (1995-2014 ortası) - 2020 hızı gözlenen trendle karşılaştırılır. Ağırlık, farkın gözlem
hatasına göre normal olasılığıdır. Gözlem ile model tanımı arasındaki farklar için hataya --extra-se eklenir.
"""

import argparse
import os

import numpy as np
import pandas as pd

from karadeniz.data import load_sla
from karadeniz.drivers import FLOWS, annual_table, basin_sla, corrected_trend, load_water, weighted_quantile

ap = argparse.ArgumentParser()
ap.add_argument("--nc", default="data/yeni_altimetri_verisi.nc", help="altimetri NetCDF dosyası")
ap.add_argument("--drivers", default="data/karadeniz_veri", help="30_fetch_drivers.py çıktı klasörü")
ap.add_argument("--out", default="results")
ap.add_argument("--extra-se", type=float, default=0.3, help="mm/yıl")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

W = annual_table(basin_sla(load_sla(a.nc)), load_water(f"{a.drivers}/su_dengesi.csv"))
z = np.load(f"{a.drivers}/ipcc_parcalar.npz")
years = list(z["yil"])
rows = []
for sc in ("ssp126", "ssp245", "ssp370", "ssp585"):
    total = np.r_[z[f"{sc}_toplam_1e"], z[f"{sc}_toplam_2e"]].astype(float)  # mm
    rate = total[:, years.index(2020)] / 15.5
    for name, flows in {"kisitsiz": None, "duzeltmesiz": [], "nehir+yagis": FLOWS[:2], "uc_akim": FLOWS}.items():
        w = np.ones(len(total))
        if flows is not None:
            b, se, _ = corrected_trend(W, flows)
            w = np.exp(-0.5 * ((rate - b) / np.hypot(se, a.extra_se)) ** 2)
        for y in (2030, 2040, 2050, 2100):
            q = weighted_quantile(total[:, years.index(y)] / 10, w, [0.5, 0.17, 0.83, 0.025, 0.975])
            rows.append((sc, name, y, *q, w.sum() ** 2 / (w**2).sum()))
cols = ["senaryo", "kisit", "yil", "orta_cm", "p17", "p83", "p2_5", "p97_5", "etkin_ornek"]
tab = pd.DataFrame(rows, columns=cols).round(1)
tab.to_csv(f"{a.out}/ar6_constrained.csv", index=False)
print(tab[tab.kisit.isin(["kisitsiz", "uc_akim"]) & (tab.yil == 2100)].to_string(index=False))
