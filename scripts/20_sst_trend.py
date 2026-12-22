"""Deniz yüzeyi sıcaklığı trendi: deniz seviyesiyle aynı yöntem, aynı dönem, iki harita yan yana."""

import argparse
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from karadeniz.data import fully_valid, load_sla, time_axes
from karadeniz.regions import region_masks
from karadeniz.sst import load_sst, nearest_cells
from karadeniz.trend import trend_ar1

ap = argparse.ArgumentParser()
ap.add_argument("--nc", default="data/yeni_altimetri_verisi.nc", help="altimetri NetCDF dosyası")
ap.add_argument("--sst", default="data/sst", help="SST_Detayli*.xlsx dosyalarının klasörü")
ap.add_argument("--out", default="results")
ap.add_argument("--radius-km", type=float, default=50)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

da = load_sla(a.nc)
tyear, months = time_axes(da)
time, slat, slon, S = load_sst(a.sst)
S = S[time.get_indexer(pd.DatetimeIndex(da.time.values).to_period("M").to_timestamp())]

full = fully_valid(da)
LON, LAT = np.meshgrid(da.longitude.values, da.latitude.values)
Y = da.values[:, full]
lat, lon = LAT[full], LON[full]
sst, sla = trend_ar1(S, tyear, months), trend_ar1(Y, tyear, months)
C10 = 1e-2  # trend_ar1 birim/1000 yıl verir; °C/10 yıl için
cells = pd.DataFrame(dict(lat=slat, lon=slon, trend_c_10yil=sst["slope"] * C10, ci95=sst["ci"] * C10))
cells["anlamli"] = cells.trend_c_10yil.abs() > cells.ci95
cells.round(4).to_csv(f"{a.out}/sst_trend_cells.csv", index=False)


def region_row(name, m_sst, m_sla):
    row = dict(bolge=name, sst_hucre=int(m_sst.sum()), sla_hucre=int(m_sla.sum()))
    for key, X, la, m, k in (("sst", S, slat, m_sst, C10), ("sla", Y, lat, m_sla, 1.0)):
        r = trend_ar1(np.average(X[:, m], axis=1, weights=np.cos(np.deg2rad(la[m]))), tyear, months)
        row[key], row[key + "_ci95"] = r["slope"][0] * k, r["ci"][0] * k
    return row


ms, my = (region_masks(p, q, a.radius_km, basin="Tum havza") for p, q in ((slat, slon), (lat, lon)))
tab = pd.DataFrame([region_row(k, ms[k], my[k]) for k in ms if ms[k].any() and my[k].any()]).round(2)
tab = tab.rename(columns={"sst": "sst_c_10yil", "sla": "sla_mm_yil"})
tab.to_csv(f"{a.out}/sst_trend_regions.csv", index=False)
print(tab.to_string(index=False))

index, near = nearest_cells(slat, slon, lat, lon)
x, y = sst["slope"][index[near]] * C10, sla["slope"][near]
r = np.corrcoef(x, y)[0, 1]
print(f"SST trendi anlamlı hücre: %{100 * cells.anlamli.mean():.0f}; iki trend haritasının korelasyonu: {r:.2f}")
print(f"Hücre SST trendi: {cells.trend_c_10yil.min():.2f} - {cells.trend_c_10yil.max():.2f} °C/10 yıl")


def raster(la, lo, v):
    """Hücre listesini harita ızgarasına yerleştirir; veri olmayan yer boş kalır."""
    return pd.DataFrame(dict(la=la, lo=lo, v=v)).pivot(index="la", columns="lo", values="v")


plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titlelocation": "left"})
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.3), sharey=True, layout="constrained")
for ax, xx, yy, v, ci, cmap, title, unit in (
    (axs[0], slon, slat, sst["slope"] * C10, sst["ci"] * C10, "YlOrRd", "Yüzey sıcaklığı", "°C / 10 yıl"),
    (axs[1], lon, lat, sla["slope"], sla["ci"], "YlGnBu", "Deniz seviyesi", "mm / yıl"),
):
    lo, hi = np.percentile(v, [2, 98])
    g = raster(yy, xx, v)
    m = ax.pcolormesh(g.columns, g.index, g, cmap=cmap, vmin=lo, vmax=hi, shading="nearest")
    ns = np.abs(v) <= ci
    ax.scatter(xx[ns][::4], yy[ns][::4], s=0.6, c="k", linewidths=0)
    ax.set_title(f"{title} trendi, 1993–2026")
    ax.set_aspect(1 / np.cos(np.deg2rad(44)))
    ax.set_xlim(27.2, 42.1)
    ax.set_ylim(40.8, 47.1)
    ax.set_xlabel("Boylam (°D)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.colorbar(m, ax=ax, label=unit, shrink=0.8, extend="both")
axs[0].set_ylabel("Enlem (°K)")
axs[1].set_title("Siyah nokta: anlamlı değil (%95)", loc="right", fontsize=7)
fig.savefig(f"{a.out}/sst_sla_trend_maps.png", dpi=200)
print("Yazıldı:", a.out)
