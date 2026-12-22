"""
2030/2050/2100: IPCC AR6 deniz seviyesi projeksiyonları, Karadeniz'deki 7 mareograf (kara hareketi hariç).

AR6'nın 2100'e kadar kullandığı "medium confidence" p-box'ı: 1e ve 2e iş akışları birlikte;
orta değer = medyanların ortalaması, olası aralık = en düşük %17 ile en yüksek %83.
Yöntem: https://github.com/Rutgers-ESSP/IPCC-AR6-Sea-Level-Projections (FAQ.md)
Değerler 1995-2014 ortalamasına göre santimetre. Altimetri trendi aynı başlangıca göre uzatılıp karşılaştırılır.

Varsayılan olarak kayıtlı results/ar6_blacksea.csv kullanılır; --download AR6 örneklerini yeniden indirir (~1,7 GB).
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from karadeniz.data import load_sla, time_axes
from karadeniz.regions import weighted_mean_series
from karadeniz.trend import trend_ar1

STORE = "https://storage.googleapis.com/ar6-lsl-simulations-public-standard/tide-gauges/full_sample_workflows_novlm"
GAUGES = {"Poti": 41, "Sivastopol": 42, "Batum": 51, "Tuapse": 215, "Burgaz": 317, "Varna": 318, "Köstence": 379}
SCENARIOS = {
    "ssp126": ("Düşük salım (SSP1-2.6)", "#1b6ca8", "o"),
    "ssp245": ("Orta salım (SSP2-4.5)", "#c77700", "s"),
    "ssp585": ("Yüksek salım (SSP5-8.5)", "#a3123a", "^"),
}
YEARS = list(range(2020, 2101, 10))
REF = 2005.0  # 1995-2014 döneminin ortası (1 Ocak 1995 - 31 Aralık 2014)


def read(store, meta, name, key):
    import numcodecs

    z = meta[f"{name}/.zarray"]
    with urlopen(f"{store}/{name}/{key}", timeout=300) as r:
        return np.frombuffer(numcodecs.get_codec(z["compressor"]).decode(r.read()), dtype=z["dtype"]).reshape(
            z["chunks"]
        )


def workflow_quantiles(workflow, scenario):
    """(3, yıl, istasyon) dizisi: %17, %50, %83, santimetre."""
    store = f"{STORE}/{workflow}/{scenario}/total-workflow.zarr"
    with urlopen(f"{store}/.zmetadata", timeout=60) as r:
        meta = json.load(r)["metadata"]
    loc = list(read(store, meta, "locations", "0"))
    sel = [loc.index(i) for i in GAUGES.values()]
    keys = [(i, j) for i in range(4) for j in range(2)]
    with ThreadPoolExecutor(4) as ex:
        got = dict(
            zip(
                keys, ex.map(lambda k: read(store, meta, "sea_level_change", f"{k[0]}.{k[1]}.0")[..., sel].copy(), keys)
            )
        )
    x = np.concatenate([np.concatenate([got[i, 0], got[i, 1]], 1)[:, : len(YEARS)] for i in range(4)])
    return np.quantile(x, [0.17, 0.5, 0.83], axis=0) / 10


def download():
    rows = []
    for sc in SCENARIOS:
        a1, a2 = workflow_quantiles("wf_1e", sc), workflow_quantiles("wf_2e", sc)
        lo, mid, hi = np.minimum(a1[0], a2[0]), (a1[1] + a2[1]) / 2, np.maximum(a1[2], a2[2])
        for i, y in enumerate(YEARS):
            for j, g in enumerate(GAUGES):
                rows.append(
                    dict(senaryo=sc, yil=y, istasyon=g, alt17_cm=lo[i, j], orta_cm=mid[i, j], ust83_cm=hi[i, j])
                )
    return pd.DataFrame(rows).round(1)


ap = argparse.ArgumentParser()
ap.add_argument("--nc", default="data/yeni_altimetri_verisi.nc", help="altimetri NetCDF dosyası")
ap.add_argument("--ar6", default="results/ar6_blacksea.csv", help="kayıtlı AR6 değerleri")
ap.add_argument("--download", action="store_true", help="AR6 örneklerini yeniden indir (numcodecs gerekir)")
ap.add_argument("--out", default="results")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

if a.download:
    ar6 = download()
    ar6.to_csv(f"{a.out}/ar6_blacksea.csv", index=False)
else:
    ar6 = pd.read_csv(a.ar6)

da = load_sla(a.nc)
tyear, months = time_axes(da)
series, _ = weighted_mean_series(da, np.ones(da.shape[1:], bool))
r = trend_ar1(series, tyear, months)
slope, ci = r["slope"][0] / 10, r["ci"][0] / 10  # cm/yıl

# Havza özeti: istasyonların ortalaması (orta) ve ortalama olası aralık
basin = ar6.groupby(["senaryo", "yil"])[["alt17_cm", "orta_cm", "ust83_cm"]].mean().reset_index()
rows = [
    dict(senaryo=SCENARIOS[x.senaryo][0], yil=x.yil, alt_cm=x.alt17_cm, orta_cm=x.orta_cm, ust_cm=x.ust83_cm)
    for x in basin.itertuples()
    if x.yil in (2030, 2050, 2100)
]
for y in (2030, 2050, 2100):
    d = y + 0.5 - REF
    rows.append(
        dict(
            senaryo="Altimetri trendi sürerse (%95)",
            yil=y,
            alt_cm=(slope - ci) * d,
            orta_cm=slope * d,
            ust_cm=(slope + ci) * d,
        )
    )
tab = pd.DataFrame(rows).round(0).astype({"alt_cm": int, "orta_cm": int, "ust_cm": int})
tab.to_csv(f"{a.out}/scenario_summary.csv", index=False)
print(tab.to_string(index=False))

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titlelocation": "left"})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.9), sharey=True, width_ratios=[3.2, 1], layout="constrained")
yearly = pd.Series(series * 100, index=np.floor(tyear).astype(int))
yearly = yearly.groupby(level=0).mean()[yearly.groupby(level=0).size() == 12]
yearly -= yearly.loc[1995:2014].mean()
ax.plot(yearly.index + 0.5, yearly, color="0.35", lw=1.2)
ax.text(1993, 14, "Uydu ölçümü\n(yıllık)", color="0.25", fontsize=8, va="bottom")
t = np.array([REF, 2100.5])
ax.plot(t, slope * (t - REF), color="0.35", ls="--", lw=1.2)
ax.text(2099, slope * 95 - 7, "Trend aynen sürerse", color="0.25", fontsize=8, ha="right", va="top")
for i, (sc, (label, color, marker)) in enumerate(SCENARIOS.items()):
    b = basin[basin.senaryo == sc]
    ax.plot(b.yil + 0.5, b.orta_cm, color=color, marker=marker, ms=4, lw=1.6, label=label)
    e = b[b.yil == 2100].iloc[0]
    bx.plot([i, i], [e.alt17_cm, e.ust83_cm], color=color, lw=5, alpha=0.35, solid_capstyle="butt")
    bx.plot(i, e.orta_cm, marker=marker, color=color, ms=6)
    bx.text(i + 0.17, e.orta_cm, f"{e.orta_cm:.0f}", color=color, va="center")
bx.plot([3, 3], [(slope - ci) * 95.5, (slope + ci) * 95.5], color="0.35", lw=5, alpha=0.35, solid_capstyle="butt")
bx.plot(3, slope * 95.5, marker="D", color="0.35", ms=5)
bx.text(3.17, slope * 95.5, f"{slope * 95.5:.0f}", color="0.25", va="center")
bx.set_xlim(-0.5, 3.9)
bx.set_xticks(range(4), ["SSP1", "SSP2", "SSP5", "Trend"], fontsize=8)
bx.set_title("2100, aralıklarıyla")
ax.set_title("Karadeniz'de deniz seviyesi değişimi")
ax.set_ylabel("1995–2014 ortalamasına göre (cm)")
ax.set_xlim(1991, 2103)
ax.legend(frameon=False, fontsize=8, loc="upper left")
for x in (ax, bx):
    x.spines[["top", "right"]].set_visible(False)
fig.savefig(f"{a.out}/ar6_scenarios.png", dpi=200)
print("Yazıldı:", a.out)
