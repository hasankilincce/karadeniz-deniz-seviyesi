"""2100 için yapay zekâ: iklim modellerinin geleceğinden öğrenip gözlenen Karadeniz'e uygulanan sinir ağı.

Her CMIP6 benzetimi bir örnektir. Ağ, bir benzetimin 1993-2024 deniz seviyesine ve senaryonun iklim zorlamasına bakıp
2030-2100 değerini öğrenir. Böylece geleceğin örneklerini görür; gözlenen 32 yıl tek başına bunu öğretemez.
  hedef       okyanus kaynaklı seviye: genleşme (zostoga) + okyanus dinamiği (zos), 1995-2014 ortalamasına göre
  bölge       Doğu Akdeniz ve Ege; bu ızgarada modellerin çoğunda Karadeniz yoktur
  sınama      her seferinde bir model ailesi (aynı kurum) bütünüyle dışarıda bırakılır
  uygulama    uydu ölçümünden su akılarının ve kara buzu payının etkisi çıkarılıp ağa verilir
  toplam      ağın sonucuna IPCC AR6'nın kara buzu ve kara suyu payı (toplam - okyanus) eklenir
"""

import argparse
import os

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xarray as xr

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from karadeniz.data import load_sla
from karadeniz.drivers import FLOWS, annual_table, basin_sla, load_water, topex_a_drift, warming, weighted_quantile

PAST, TARGETS = np.arange(1993, 2025), np.arange(2030, 2101, 10)
SCENARIOS = ["ssp126", "ssp245", "ssp370", "ssp585"]

ap = argparse.ArgumentParser()
ap.add_argument("--nc", default="data/yeni_altimetri_verisi.nc", help="altimetri NetCDF dosyası")
ap.add_argument("--drivers", default="data/karadeniz_veri", help="30_fetch_drivers.py çıktı klasörü")
ap.add_argument("--ssp", default="data/blacksea_ml_basin_monthly_summary_1980_2100.parquet")
ap.add_argument("--gauges", default="data/SLSAOv3.nc", help="kara buzu parmak izi için")
ap.add_argument("--cmip6", default="data/cmip6_okyanus.csv", help="42_prepare_cmip6.py çıktısı")
ap.add_argument("--out", default="results")
ap.add_argument("--seeds", type=int, default=8)
ap.add_argument("--epochs", type=int, default=400)
ap.add_argument("--copies", type=int, default=20, help="benzetim başına, farklı gürültü eklenmiş kopya sayısı")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.set_num_threads(2)

F = pd.read_parquet(a.ssp, columns=["scenario", "year", "erf_total_wm2"]).groupby(["scenario", "year"]).mean()
erf = F.erf_total_wm2.unstack("scenario")
temp = erf.apply(lambda f: pd.Series(warming(f.to_numpy(float)), f.index))
temp = temp - temp.loc[1995:2014].mean()
heat = temp.cumsum() - temp.cumsum().loc[1995:2014].mean()

C = pd.read_csv(a.cmip6)
runs = []
for (model, sc), g in C.groupby(["model", "senaryo"]):
    s = (g.set_index("yil").zos_cm + g.set_index("yil").zostoga_cm).sort_index()
    s = s - s.loc[1995:2014].mean()
    full = s.reindex(range(s.index[0], 2106))  # veri 2099'da bitiyor; 2100 son yılların ortalamasıdır
    smooth = full.rolling(11, center=True, min_periods=5).mean()  # iç salınım değil, iklim sinyali öğrenilsin
    if s.reindex(np.r_[PAST, 2095]).notna().all() and sc in SCENARIOS:
        runs.append((model, sc, s.loc[PAST].to_numpy(), smooth.reindex(TARGETS).to_numpy()))
family = np.array([r[0].split("-")[0].rstrip("0123456789") for r in runs])
family[family == "UKESM"] = "HadGEM"  # ortak okyanus ve atmosfer kökeni
scen = np.array([r[1] for r in runs])
past, future = np.stack([r[2] for r in runs]), np.stack([r[3] for r in runs])
print(f"{len(runs)} benzetim, {len({r[0] for r in runs})} model, {len(set(family))} aile")

# Gözlem: kayması düzeltilmiş uydu - su akılarının payı - kara buzunun payı
raw = basin_sla(load_sla(a.nc))
W = annual_table(raw - topex_a_drift(raw.index) / 10, load_water(f"{a.drivers}/su_dengesi.csv")).reindex(PAST)
t = PAST - PAST.mean()
X = np.column_stack([np.ones(len(t)), t, W[FLOWS]])
c = np.linalg.lstsq(X, W.SLA.to_numpy(), rcond=None)[0]
obs = (W.SLA - W[FLOWS].to_numpy() @ c[2:]).to_numpy() / 10
plain = W.SLA.to_numpy() / 10  # duyarlılık: su akıları ayıklanmadan
g = xr.open_dataset(a.gauges)
i = int(np.flatnonzero((g.lat > 40.9) & (g.lat < 47.3) & (g.lon > 27.4) & (g.lon < 42))[0])
ice = pd.Series((g.SLF + g.GRD).values[:, i] / 10, g.year.values.astype(int)).reindex(PAST)
ice = ice.fillna(pd.Series(np.polyval(np.polyfit(ice.dropna().index, ice.dropna(), 2), PAST), PAST)).to_numpy()
base = (PAST >= 1995) & (PAST <= 2014)
obs, plain = (v - ice - (v - ice)[base].mean() for v in (obs, plain))
slope = np.polyfit(t, obs, 1)
noise = (obs - np.polyval(slope, t)).std(ddof=2)
lag1 = np.clip(np.corrcoef((r := obs - np.polyval(slope, t))[1:], r[:-1])[0, 1], 0, 0.9)
inner = np.array([(p - np.polyval(np.polyfit(t, p, 1), t)).std(ddof=2) for p in past])
print(
    f"gözlenen okyanus payı: {10 * slope[0]:.2f} mm/yıl, kalıntı {noise:.1f} cm; modellerde {np.median(inner):.1f} cm"
)


def disturbed(p, rng, copies):
    """Karadeniz modellerden oynaktır: her kopyaya gözlenen kalıntıya denk, otokorelasyonlu gürültü eklenir."""
    extra = np.sqrt(np.maximum(noise**2 - inner[:, None] ** 2, 0))
    out = []
    for _ in range(copies):
        e = rng.normal(size=p.shape)
        for k in range(1, p.shape[1]):
            e[:, k] = lag1 * e[:, k - 1] + np.sqrt(1 - lag1**2) * e[:, k]
        q = p + extra * e
        out.append(q - q[:, base].mean(1, keepdims=True))
    return np.concatenate(out)


def features(p, sc):
    """Geçmişin eğimi ve dörder yıllık ortalamaları + senaryonun hedef yıllardaki ısınması ve birikimli ısınması."""
    b = (p @ t)[:, None] / (t @ t) * 10
    f = np.stack([np.r_[temp.loc[TARGETS, s] / 3, heat.loc[TARGETS, s] / 150] for s in sc])
    return np.column_stack([b, p.reshape(len(p), 8, 4).mean(2) / 3, f])


def network(Z, Y, Q, seed):
    torch.manual_seed(seed)
    m, s = Z.mean(0), Z.std(0) + 1e-6
    ym, ys = np.nanmean(Y, 0), np.nanstd(Y)
    x, y = (torch.tensor(v, dtype=torch.float32) for v in ((Z - m) / s, (Y - ym) / ys))
    keep = torch.isfinite(y)
    y = torch.nan_to_num(y)
    net = nn.Sequential(nn.Linear(Z.shape[1], 24), nn.GELU(), nn.Dropout(0.1), nn.Linear(24, Y.shape[1]))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-2)
    for _ in range(a.epochs):
        opt.zero_grad()
        (((net(x) - y) ** 2) * keep).sum().div(keep.sum()).backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        return net(torch.tensor((Q - m) / s, dtype=torch.float32)).numpy() * ys + ym


def ridge(Z, Y, Q, penalty=0.1):
    m, s = Z.mean(0), Z.std(0) + 1e-6
    Z, Q = (Z - m) / s, (Q - m) / s
    out = np.empty((len(Q), Y.shape[1]))
    for j in range(Y.shape[1]):
        ok = np.isfinite(Y[:, j])
        A, y = Z[ok], Y[ok, j]
        out[:, j] = y.mean() + Q @ np.linalg.solve(
            A.T @ A + penalty * len(A) * np.eye(A.shape[1]), A.T @ (y - y.mean())
        )
    return out


rng = np.random.default_rng(0)
tested = {k: np.full_like(future, np.nan) for k in ("senaryo ortalamasi", "ridge", "yapay zeka")}
line = np.full_like(future, np.nan)
seen = disturbed(past, rng, 1)  # sınamada da ağa gürültülü geçmiş verilir
for fam in np.unique(family):
    out, tr = family == fam, family != fam
    for sc in set(scen[out]):
        tested["senaryo ortalamasi"][out & (scen == sc)] = np.nanmean(future[tr & (scen == sc)], 0)
    idx = np.flatnonzero(tr)
    big = disturbed(past, rng, a.copies).reshape(a.copies, len(runs), -1)[:, idx].reshape(-1, len(PAST))
    Z, Y = features(big, np.tile(scen[idx], a.copies)), np.tile(future[idx], (a.copies, 1))
    Q = features(seen[out], scen[out])
    tested["ridge"][out] = ridge(Z, Y, Q)
    tested["yapay zeka"][out] = np.mean([network(Z, Y, Q, s) for s in range(a.seeds)], 0)
b = seen @ t / (t @ t)
tested["egimi uzatma"] = b[:, None] * (TARGETS - 2004.5)
skill = []
for k, p in tested.items():
    e = p - future
    for y in (2030, 2050, 2100):
        j = int(np.flatnonzero(TARGETS == y)[0])
        skill.append((k, y, np.isfinite(e[:, j]).sum(), np.sqrt(np.nanmean(e[:, j] ** 2)), np.nanmean(e[:, j])))
skill = pd.DataFrame(skill, columns=["yontem", "yil", "benzetim", "rmse_cm", "yanlilik_cm"]).round(2)
names, last = np.unique(family), len(TARGETS) - 1
draws = rng.integers(0, len(names), (4000, len(names)))  # benzetimler değil, bağımsız sayılabilecek aileler çekilir
for k in tested:
    if k != "yapay zeka":
        sums = [[np.nansum((p[family == f, last] - future[family == f, last]) ** 2) for f in names]
                for p in (tested["yapay zeka"], tested[k])]  # fmt: skip
        gain = 100 * (1 - np.sqrt(np.array(sums[0])[draws].sum(1) / np.array(sums[1])[draws].sum(1)))
        skill.loc[(skill.yontem == k) & (skill.yil == 2100), ["yz_kazanci", "alt95", "ust95"]] = np.round(
            [100 * (1 - np.sqrt(sum(sums[0]) / sum(sums[1]))), *np.percentile(gain, [2.5, 97.5])], 1
        )
skill.to_csv(f"{a.out}/climate_ai_skill.csv", index=False)
print(skill.to_string(index=False))

big = disturbed(past, rng, a.copies)
Z, Y = features(big, np.tile(scen, a.copies)), np.tile(future, (a.copies, 1))
Q = features(np.repeat(obs[None], len(SCENARIOS), 0), SCENARIOS)
ocean = np.mean([network(Z, Y, Q, s) for s in range(a.seeds)], 0)
Q = features(np.repeat(plain[None], len(SCENARIOS), 0), SCENARIOS)
other = np.mean([network(Z, Y, Q, s) for s in range(a.seeds)], 0)
prior = np.stack(
    [np.nanmean(future[scen == s], 0) if (scen == s).any() else np.full(len(TARGETS), np.nan) for s in SCENARIOS]
)
ar6 = np.load(f"{a.drivers}/ipcc_parcalar.npz")
at = [int(np.flatnonzero(ar6["yil"] == y)[0]) for y in TARGETS]
error = tested["yapay zeka"] - future
rows = []
for k, sc in enumerate(SCENARIOS):
    land = np.vstack([ar6[f"{sc}_toplam_{w}"] - ar6[f"{sc}_okyanus"] for w in ("1e", "2e")])[:, at].astype(float) / 10
    own = np.median(ar6[f"{sc}_okyanus"][:, at], 0) / 10
    for j, y in enumerate(TARGETS):
        spread = error[:, j][np.isfinite(error[:, j])]
        total = land[:, j] + ocean[k, j] + rng.choice(spread, len(land))
        q = weighted_quantile(total, np.ones(len(total)), [0.5, 0.17, 0.83, 0.025, 0.975])
        rows.append((sc, int(y), ocean[k, j], other[k, j], prior[k, j], own[j], np.median(land[:, j]), *q))
cols = [
    "senaryo",
    "yil",
    "yz_okyanus_cm",
    "yz_okyanus_su_ayiklanmadan",
    "model_ort_okyanus_cm",
    "ar6_okyanus_cm",
    "kara_buzu_cm",
]
tab = pd.DataFrame(rows, columns=cols + ["toplam_cm", "p17", "p83", "p2_5", "p97_5"]).round(1)
tab.to_csv(f"{a.out}/climate_ai_projection.csv", index=False)
print(tab[tab.yil.isin([2030, 2050, 2100])].to_string(index=False))

fig, ax = plt.subplots(figsize=(6.2, 5.4), layout="constrained")
j = len(TARGETS) - 1
for sc, color in zip(SCENARIOS, ("#12687F", "#5B8C3A", "#C98A1B", "#B14A12")):
    m = scen == sc
    if not m.any():
        continue
    ax.scatter(future[m, j], tested["yapay zeka"][m, j], s=26, color=color, label=sc.upper())
span = [np.nanmin(future[:, j]) - 3, np.nanmax(future[:, j]) + 3]
ax.plot(span, span, color="#9DB2BC", lw=1)
ax.set(xlabel="İklim modelinin 2100 değeri (cm)", ylabel="Yapay zekânın tahmini (cm)", xlim=span, ylim=span)
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(f"{a.out}/climate_ai_skill.png", dpi=170)
