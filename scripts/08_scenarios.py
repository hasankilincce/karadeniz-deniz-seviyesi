"""
Uzak yıllar (2030/2050/2100): Karadeniz'in küresel ortalama deniz seviyesine (GMSL) tepkisini VERİDEN öğren,
sonra IPCC senaryo eğrilerine uygula. (Sinir ağı eğitim aralığının dışına çıkamadığı için bu kısım regresyonla yapılır.)

  SLA_hücre(yıl) = a + beta * GMSL(yıl) + e      (yıllık ortalamalar, 1993-2025)
  Projeksiyon     : Δ(y) = beta * (S(y) - G0),  G0 = GMSL'nin 2016-2025 ortalaması  (2016-2025'e göre artış)
  Belirsizlik     : beta hatası (AR(1) düzeltmeli) -> %95 aralık; senaryolar arası fark ayrıca verilir.

Girdiler
  --gmsl       NASA küresel ortalama deniz seviyesi txt/csv (boşlukla ayrılı; # ve HDR satırları atlanır)
               --ycol (ondalık yıl sütunu, 0 tabanlı, varsayılan 2) ve --vcol (değer sütunu, varsayılan 5), --gmsl-units mm
  --scenarios  CSV: ilk sütun 'year', diğerleri senaryo adları (ör. low,mid,high); değerler 1995-2014'e göre artış
               (--scen-units m). Başka referans kullanıyorsa --scen-ref-start/--scen-ref-end ile belirtin.
"""

import argparse
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from karadeniz.data import fully_valid, load_sla, time_axes
from karadeniz.regions import region_masks
from karadeniz.trend import trend_ar1

ap = argparse.ArgumentParser()
ap.add_argument("--nc", default="data/yeni_altimetri_verisi.nc", help="altimetri NetCDF dosyası")
ap.add_argument("--gmsl", required=True)
ap.add_argument("--scenarios", required=True)
ap.add_argument("--out", default="results")
ap.add_argument("--ycol", type=int, default=2)
ap.add_argument("--vcol", type=int, default=5)
ap.add_argument("--gmsl-units", default="mm", choices=["mm", "m"])
ap.add_argument("--scen-units", default="m", choices=["mm", "m"])
ap.add_argument("--scen-ref-start", type=float, default=1995)
ap.add_argument("--scen-ref-end", type=float, default=2014)
ap.add_argument("--years", type=int, nargs="+", default=[2030, 2050, 2100])
ap.add_argument("--radius-km", type=float, default=50)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

# ---- GMSL oku, yıllık ortalama, 1995-2014 referansı ----
rows = []
for ln in open(a.gmsl, encoding="utf-8", errors="ignore"):
    ln = ln.strip()
    if not ln or ln.startswith("#") or ln.startswith("HDR"):
        continue
    p = ln.replace(",", " ").split()
    try:
        rows.append((float(p[a.ycol]), float(p[a.vcol])))
    except (ValueError, IndexError):
        continue
g = pd.DataFrame(rows, columns=["t", "v"])
g["v"] *= 1e-3 if a.gmsl_units == "mm" else 1
print("GMSL ilk satırlar:\n", g.head(3).to_string(index=False), f"\n{len(g)} kayıt, {g.t.min():.2f}-{g.t.max():.2f}")
g["year"] = np.floor(g.t).astype(int)
gy = g.groupby("year").v.agg(["mean", "count"])
gy = gy[gy["count"] >= 6]["mean"]  # eksik yılları at
gy = gy - gy.loc[int(a.scen_ref_start) : int(a.scen_ref_end)].mean()  # 1995-2014'e göre

# ---- altimetri yıllık ortalama (yalnızca tam yıllar) ----
da = load_sla(a.nc)
tyear, months = time_axes(da)
yrs = np.floor(tyear).astype(int)
full_years = [y for y in np.unique(yrs) if (yrs == y).sum() == 12 and y in gy.index]
print("Regresyon yılları:", full_years[0], "-", full_years[-1], f"(n={len(full_years)})")
sel = np.isin(yrs, full_years)
valid = fully_valid(da)
H, W = valid.shape
A = da.values[sel][:, valid]  # (T_sel, Ns)
Ya = A.reshape(len(full_years), 12, -1).mean(1)  # yıllık (n, Ns)
G = gy.loc[full_years].to_numpy()


def fit_beta(Yy, G):
    """Yy (n,N). Döner: beta, se (AR(1) düzeltmeli), ci, sigma_res."""
    n = len(G)
    X = np.column_stack([np.ones(n), G - G.mean()])
    B = np.linalg.lstsq(X, Yy, rcond=None)[0]
    E = Yy - X @ B
    sig2 = (E**2).sum(0) / (n - 2)
    se0 = np.sqrt(sig2 / ((G - G.mean()) ** 2).sum())
    r1 = np.clip((E[1:] * E[:-1]).sum(0) / (E**2).sum(0), 0, 0.95)
    neff = n * (1 - r1) / (1 + r1)
    se = se0 * np.sqrt(n / neff)
    return B[1], se, stats.t.ppf(0.975, np.maximum(neff - 2, 2)) * se, np.sqrt(sig2), neff


beta, se, ci, sres, neff = fit_beta(Ya, G)
print(
    f"Hücre beta: ort {beta.mean():.2f} (min {beta.min():.2f}, max {beta.max():.2f}); "
    f"anlamlı (beta≠0) hücre oranı %{100 * (np.abs(beta) > ci).mean():.0f}"
)
w = np.cos(np.deg2rad(np.repeat(da.latitude.values[:, None], W, 1)))[valid]
basin = (Ya * w).sum(1) / w.sum()
bb, bse, bci, bsres, bneff = fit_beta(basin[:, None], G)
print(
    f"HAVZA ORTALAMASI: beta = {bb[0]:.2f} ± {bci[0]:.2f} (%95), n_eff={bneff[0]:.0f}, kalıntı std={100 * bsres[0]:.1f} cm"
)

# ---- senaryolar: ortak referans (1995-2014) ----
sc = pd.read_csv(a.scenarios)
sc = sc.set_index(sc.columns[0])
sc.index = sc.index.astype(int)
if a.scen_units == "mm":
    sc = sc * 1e-3
if (a.scen_ref_start, a.scen_ref_end) != (1995, 2014):
    print("UYARI: senaryo referansı 1995-2014 değil; GMSL'yi aynı referansa getirmek için --scen-ref-* kullanıldı.")
G0 = gy.loc[2016:2025].mean()
print(f"GMSL 2016-2025 ortalaması (1995-2014'e göre): {100 * G0:.1f} cm")

# ---- bölge maskeleri ----
LON, LAT = np.meshgrid(da.longitude.values, da.latitude.values)
masks = region_masks(LAT, LON, a.radius_km, basin="Tum havza")

out, reg_rows = [], []
for name, m in masks.items():
    mm = m[valid]
    if mm.sum() == 0:
        continue
    ser = (Ya[:, mm] * w[mm]).sum(1) / w[mm].sum()
    b, bs, bc, sr, _ = fit_beta(ser[:, None], G)
    for s in sc.columns:
        for y in a.years:
            if y not in sc.index:
                continue
            d = sc.loc[y, s] - G0
            reg_rows.append(
                dict(
                    bolge=name,
                    senaryo=s,
                    yil=y,
                    beta=b[0],
                    artis_cm=100 * b[0] * d,
                    beta_belirsizligi_pm_cm=100 * bc[0] * abs(d),
                    dogal_degiskenlik_std_cm=100 * sr[0],
                    kuresel_artis_cm=100 * d,
                )
            )
tab = pd.DataFrame(reg_rows).round(2)
tab.to_csv(f"{a.out}/scenario_regions.csv", index=False)
print("\nTüm havza, 2016-2025'e göre artış (cm):")
print(tab[tab.bolge == "Tum havza"].drop(columns="bolge").to_string(index=False))

# doğrusal trend ile karşılaştırma (düz çizgi uzatması)
lin = trend_ar1(basin, np.array(full_years, float) + 0.5, np.ones(len(full_years), int), seasonal=False)
print(
    f"\nKarşılaştırma: düz çizgi trendi {lin['slope'][0]:.2f} mm/yıl -> 2100'de 2016-2025'e göre ≈ {lin['slope'][0] * (2100 - 2020.5) / 10:.0f} cm"
)

# ---- haritalar ----
yy = [y for y in a.years if y in sc.index]
fig, axs = plt.subplots(len(sc.columns), len(yy), figsize=(5 * len(yy), 3.6 * len(sc.columns)), squeeze=False)
lat, lon = da.latitude.values, da.longitude.values
allv = [100 * beta * (sc.loc[y, s] - G0) for s in sc.columns for y in yy]
vmax = np.nanmax(allv)
for i, s in enumerate(sc.columns):
    for j, y in enumerate(yy):
        gr = np.full(H * W, np.nan)
        gr[valid.ravel()] = 100 * beta * (sc.loc[y, s] - G0)
        mm_ = axs[i, j].pcolormesh(lon, lat, gr.reshape(H, W), cmap="YlOrRd", vmin=0, vmax=vmax, shading="nearest")
        axs[i, j].set_title(f"{s}, {y}")
        axs[i, j].set_aspect(1 / np.cos(np.deg2rad(44)))
fig.colorbar(mm_, ax=axs, shrink=0.6, label="Artış, 2016-2025'e göre (cm)")
fig.savefig(f"{a.out}/scenario_maps.png", dpi=150, bbox_inches="tight")
pd.DataFrame(dict(lat=LAT[valid], lon=LON[valid], beta=beta, beta_ci95=ci)).round(3).to_csv(
    f"{a.out}/beta_cells.csv", index=False
)
print("Yazıldı:", a.out)
