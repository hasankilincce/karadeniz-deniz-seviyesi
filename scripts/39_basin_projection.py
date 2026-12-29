"""Bütün Karadeniz için tek yükselme hızı ve 2030-2100 tahmini, TOPEX-A kayması düzeltilerek."""

import argparse
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from karadeniz.data import load_sla
from karadeniz.drivers import (
    FLOWS,
    annual_table,
    basin_sla,
    corrected_trend,
    load_water,
    monthly_trend,
    topex_a_drift,
    weighted_quantile,
)

NAMES = {"ssp126": "Düşük", "ssp245": "Orta", "ssp370": "Yüksek", "ssp585": "Çok yüksek"}
COLORS = {"ssp126": "#12687F", "ssp245": "#5B8C3A", "ssp370": "#C98A1B", "ssp585": "#B14A12"}

ap = argparse.ArgumentParser()
ap.add_argument("--nc", default="data/yeni_altimetri_verisi.nc", help="altimetri NetCDF dosyası")
ap.add_argument("--drivers", default="data/karadeniz_veri", help="30_fetch_drivers.py çıktı klasörü")
ap.add_argument("--out", default="results")
ap.add_argument("--structural", type=float, default=0.3, help="trende eklenen yapısal hata, mm/yıl")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

raw = basin_sla(load_sla(a.nc))  # cm
fixed = raw - topex_a_drift(raw.index) / 10
last = raw.index[-1].year
rows = []
for y0, y1 in ((1993, 2022), (1993, 2024), (1993, last), (2003, 2023), (2010, last)):
    for name, s in (("ham", raw), ("duzeltilmis", fixed)):
        part = s[(s.index.year >= y0) & (s.index.year <= y1)]
        if len(part) >= 60:
            rows.append((y0, y1, name, *(10 * v for v in monthly_trend(part))))
trend = pd.DataFrame(rows, columns=["ilk_yil", "son_yil", "seri", "mm_yil", "ci95"]).round(2)
trend.to_csv(f"{a.out}/basin_trend.csv", index=False)
print(trend.to_string(index=False))

water, ar6 = load_water(f"{a.drivers}/su_dengesi.csv"), np.load(f"{a.drivers}/ipcc_parcalar.npz")
years = ar6["yil"]
at2020 = int(np.where(years == 2020)[0][0])
rows = []
for series, s in (("ham", raw), ("duzeltilmis", fixed)):
    T = annual_table(s, water)
    for name, cols in {"yok": [], "nehir+yagis": FLOWS[:2], "uc_akim": FLOWS}.items():
        b, se, _ = corrected_trend(T, cols)
        for sc in NAMES:
            total = np.vstack([ar6[f"{sc}_toplam_{w}"] for w in ("1e", "2e")]).astype(float)
            pace = total[:, at2020] / (2020 - 2004.5)
            w = np.exp(-0.5 * ((pace - b) / np.hypot(se, a.structural)) ** 2)
            for j, y in enumerate(years):
                q = weighted_quantile(total[:, j] / 10, w, [0.5, 0.17, 0.83, 0.025, 0.975])
                rows.append((series, name, round(b, 2), sc, int(y), *q))
cols = ["seri", "ayiklanan", "trend_mm_yil", "senaryo", "yil", "orta_cm", "p17", "p83", "p2_5", "p97_5"]
tab = pd.DataFrame(rows, columns=cols).round(1)
tab.to_csv(f"{a.out}/basin_projection.csv", index=False)
main = tab[(tab.seri == "duzeltilmis") & (tab.ayiklanan == "uc_akim")]
print(main[main.yil.isin([2030, 2040, 2050, 2100])].to_string(index=False))

fig, ax = plt.subplots(figsize=(9, 5.2), layout="constrained")
year = fixed.groupby(fixed.index.year).agg(["mean", "count"]).query("count == 12")["mean"]
ax.plot(year.index, year - year.loc[1995:2014].mean(), color="#0E2B3C", lw=1.6)
ax.annotate("Uydu ölçümü", (2001, 11), color="#0E2B3C", ha="center")
for sc in NAMES:
    m = main[main.senaryo == sc]
    ax.plot(m.yil, m.orta_cm, color=COLORS[sc], lw=2.2)
    if sc in ("ssp126", "ssp585"):
        ax.fill_between(m.yil, m.p17, m.p83, color=COLORS[sc], alpha=0.16, lw=0)
    end = m.iloc[-1]
    ax.annotate(f"{NAMES[sc]}: {end.orta_cm:.0f} cm", (end.yil, end.orta_cm), xytext=(6, 0), textcoords="offset points",
                color=COLORS[sc], va="center")  # fmt: skip
ax.axhline(0, color="#9DB2BC", lw=0.8)
ax.set(xlim=(1993, 2118), ylabel="Deniz seviyesi (cm, 1995–2014 ortalamasına göre)", xticks=range(2000, 2101, 20))
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(f"{a.out}/basin_projection.png", dpi=170)
