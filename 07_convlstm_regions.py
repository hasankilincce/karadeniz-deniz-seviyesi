"""ConvLSTM bölge tablosu + İngilizce beceri haritaları. 04_convlstm.py çıktılarını kullanır (yeniden eğitim gerekmez).
python 07_convlstm_regions.py --nc yeni_altimetri_verisi.nc --npz out/convlstm_cell_rmse.npz [--future out/convlstm_future_cells.npz] --out out
"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from utils import *

ap = argparse.ArgumentParser()
ap.add_argument("--nc", required=True); ap.add_argument("--npz", required=True)
ap.add_argument("--future"); ap.add_argument("--out", default="out"); ap.add_argument("--radius-km", type=float, default=50)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
HS = (1, 3, 6, 12); MODELS = ("ConvLSTM", "trend+season", "AR2", "persistence")

da = load_sla(a.nc); lat, lon = da.latitude.values, da.longitude.values
z = np.load(a.npz); sea = z["sea"]; H, W = int(z["H"]), int(z["W"])
LON, LAT = np.meshgrid(lon, lat)
masks = {"Whole basin": np.ones((H, W), bool)}
for k, (la, lo) in POINTS.items(): masks[k] = haversine_km(LAT, LON, la, lo) <= a.radius_km
for k, (la0, la1, lo0, lo1) in BOXES.items(): masks[k] = (LAT >= la0) & (LAT <= la1) & (LON >= lo0) & (LON <= lo1)

rows = []
for name, m in masks.items():
    ms = m.ravel()[sea]
    if ms.sum() == 0: continue
    for h in HS:
        r = {k: 100 * np.sqrt(np.mean(z[f"{k}_h{h}"][ms] ** 2)) for k in MODELS}
        rows.append(dict(region=name, cells=int(ms.sum()), horizon_months=h, **{f"RMSE_{k}_cm": v for k, v in r.items()},
                         skill_vs_trend_season=1 - r["ConvLSTM"] / r["trend+season"], skill_vs_AR2=1 - r["ConvLSTM"] / r["AR2"]))
tab = pd.DataFrame(rows).round(3); tab.to_csv(f"{a.out}/convlstm_regional_rmse.csv", index=False)
pd.set_option("display.width", 200)
print(tab[tab.horizon_months.isin([1, 3])].to_string(index=False))

fig, axs = plt.subplots(2, 4, figsize=(18, 6.5))
for row, ref in enumerate(("trend+season", "AR2")):
    for j, h in enumerate(HS):
        g = np.full(H * W, np.nan); g[sea] = 1 - z[f"ConvLSTM_h{h}"] / z[f"{ref}_h{h}"]
        mm = axs[row, j].pcolormesh(lon, lat, g.reshape(H, W), cmap="RdBu", vmin=-.3, vmax=.3, shading="nearest")
        axs[row, j].set_title(f"{h}-month horizon: skill vs {ref}"); axs[row, j].set_aspect(1 / np.cos(np.deg2rad(44)))
fig.colorbar(mm, ax=axs, shrink=.6, label="1 - RMSE_ConvLSTM / RMSE_reference  (>0: ConvLSTM better)")
fig.savefig(f"{a.out}/fig_skill_maps_en.png", dpi=170, bbox_inches="tight")

if a.future and os.path.exists(a.future):
    f = np.load(a.future); wts = np.cos(np.deg2rad(LAT)).ravel()[sea]; out = []
    for name, m in masks.items():
        ms = m.ravel()[sea]
        if ms.sum() == 0: continue
        r = {"region": name}
        for j, h in enumerate(HS): r[f"{f['dates'][j]} (+{h} mo)"] = np.average(f[f"fc_h{h}"][ms], weights=wts[ms])
        out.append(r)
    ft = pd.DataFrame(out).round(3); ft.to_csv(f"{a.out}/convlstm_future_regions.csv", index=False)
    print("\nRegional mean ConvLSTM forecast (m):\n", ft.to_string(index=False))
