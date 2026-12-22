"""Rapor için İngilizce şekiller: trend haritası, bölge haritası, bölgesel trend çubukları, uzatma (projeksiyon) şekilleri."""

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
ap.add_argument("--radius-km", type=float, default=50)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
da = load_sla(a.nc)
tyear, months = time_axes(da)
T, H, W = da.shape
lat, lon = da.latitude.values, da.longitude.values
LON, LAT = np.meshgrid(lon, lat)
full = fully_valid(da)
asp = 1 / np.cos(np.deg2rad(44))
t_end = tyear[-1] + 1 / 12

# 1) trend haritası
Y = da.values.reshape(T, -1)[:, full.ravel()]
r = trend_ar1(Y, tyear, months)


def put(v):
    g = np.full(H * W, np.nan)
    g[full.ravel()] = v
    return g.reshape(H, W)


slope, ci = put(r["slope"]), put(r["ci"])
ns = full & (np.abs(slope) <= ci)
fig, ax = plt.subplots(figsize=(10.5, 5))
vmin, vmax = np.nanpercentile(slope, [2, 98])
m = ax.pcolormesh(lon, lat, np.ma.masked_invalid(slope), cmap="RdYlBu_r", vmin=vmin, vmax=vmax, shading="nearest")
ax.scatter(LON[ns][::2], LAT[ns][::2], s=1.5, c="k", alpha=0.6, label="Not significant at 95%")
ax.set_aspect(asp)
ax.set_xlabel("Longitude (°E)")
ax.set_ylabel("Latitude (°N)")
ax.set_title("Local sea-level trend, Jan 1993 – Apr 2026 (mm/yr)")
ax.legend(loc="lower left", markerscale=6)
fig.colorbar(m, ax=ax, label="mm/yr", shrink=0.85)
fig.savefig(f"{a.out}/fig_trend_map_en.png", dpi=170, bbox_inches="tight")
plt.close(fig)

# 2) bölge haritası + trend çubukları
masks = region_masks(LAT, LON, a.radius_km)
EN = {
    "Bati acik deniz": "Western open sea",
    "Dogu acik deniz": "Eastern open sea",
    "Merkez acik deniz": "Central open sea",
    "Kuzeybati sig": "North-western shelf",
}
fig, ax = plt.subplots(figsize=(10.5, 5))
ax.set_facecolor("#f1efe8")
ax.pcolormesh(lon, lat, np.where(full, 0.0, np.nan), cmap="Greys", vmin=-1, vmax=1, shading="nearest")
for i, (k, mk) in enumerate(masks.items()):
    mk = mk & full
    ax.scatter(LON[mk], LAT[mk], s=3, color=plt.cm.tab10(i), label=EN.get(k, k))
ax.set_aspect(asp)
ax.set_xlabel("Longitude (°E)")
ax.set_ylabel("Latitude (°N)")
ax.legend(fontsize=7, loc="upper left", markerscale=3)
ax.set_title(f"Analysis regions (coastal: sea cells within {a.radius_km:.0f} km of the town)")
fig.savefig(f"{a.out}/fig_regions_map_en.png", dpi=170, bbox_inches="tight")
plt.close(fig)

names, sl, cis = [], [], []
for k, mk in masks.items():
    s, n = weighted_mean_series(da, mk)
    if n == 0:
        continue
    rr = trend_ar1(s, tyear, months)
    names.append(EN.get(k, k))
    sl.append(rr["slope"][0])
    cis.append(rr["ci"][0])
s, _ = weighted_mean_series(da, np.ones((H, W), bool))
rr = trend_ar1(s, tyear, months)
names.insert(0, "Whole basin")
sl.insert(0, rr["slope"][0])
cis.insert(0, rr["ci"][0])
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.barh(names, sl, xerr=cis, capsize=3, color="#5b7db1")
ax.axvline(0, c="k", lw=0.8)
ax.invert_yaxis()
ax.set_xlabel("Trend (mm/yr), error bars: 95% interval (AR(1)-adjusted)")
fig.savefig(f"{a.out}/fig_regional_trends_en.png", dpi=170, bbox_inches="tight")
plt.close(fig)

# 3) projeksiyon: yelpaze şekli (tüm havza) + harita
yrs_f = np.arange(2026, 2101)
d = yrs_f - t_end
ann = pd.Series(s).groupby(np.floor(tyear).astype(int)).agg(["mean", "count"])
ann = ann[ann["count"] == 12]["mean"]
fit_end = np.polyval(np.polyfit(tyear, s, 1), t_end)
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(ann.index + 0.5, 100 * ann.values, "o-", color="#1f3a5f", ms=3, label="Annual mean (observed)")
ax.plot(
    yrs_f,
    100 * (fit_end + rr["slope"][0] * 1e-3 * d),
    color="#b00020",
    label=f"Trend continues ({rr['slope'][0]:.1f} mm/yr)",
)
ax.fill_between(
    yrs_f,
    100 * (fit_end + (rr["slope"][0] - rr["ci"][0]) * 1e-3 * d),
    100 * (fit_end + (rr["slope"][0] + rr["ci"][0]) * 1e-3 * d),
    color="#b00020",
    alpha=0.15,
    label="95% interval of the rate",
)
ax.plot(yrs_f, 100 * (fit_end + 1.7e-3 * d), "k--", lw=0.8, label="Rate 1.7 mm/yr (1993–2022 trend)")
ax.plot(yrs_f, 100 * (fit_end + 3.6e-3 * d), "k:", lw=1, label="Rate 3.6 mm/yr (1993–2014 trend)")
ax.set_xlabel("Year")
ax.set_ylabel("Sea level anomaly (cm)")
ax.legend(fontsize=7, loc="upper left")
ax.set_title("Black Sea basin mean: linear-trend continuation (not a forecast)")
fig.savefig(f"{a.out}/fig_projection_basin_en.png", dpi=170, bbox_inches="tight")
plt.close(fig)

ys = [2030, 2050, 2100]
fig, axs = plt.subplots(1, 3, figsize=(15.5, 3.8))
vmx = np.nanmax(r["slope"]) * (2100 - t_end) / 10
for j, y in enumerate(ys):
    mm = axs[j].pcolormesh(
        lon, lat, put(r["slope"] * (y - t_end) / 10), cmap="YlOrRd", vmin=0, vmax=vmx, shading="nearest"
    )
    axs[j].set_title(f"{y}: rise if the local trend continues (cm)")
    axs[j].set_aspect(asp)
fig.colorbar(mm, ax=axs, shrink=0.8, label="cm relative to end of 2026 record")
fig.savefig(f"{a.out}/fig_projection_maps_en.png", dpi=170, bbox_inches="tight")
print("figures written to", a.out)
