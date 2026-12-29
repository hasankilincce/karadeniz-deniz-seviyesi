"""ConvLSTM'e rüzgâr, su akıları, SST ve tuzluluk birlikte verilince tahmin iyileşiyor mu?

  ConvLSTM               yalnızca deniz seviyesi haritaları
  ConvLSTM+hepsi         ek olarak rüzgâr gerilmesi, SST ve tuzluluk haritaları; nehir, yağış, buharlaşma
  dogrusal+duzeltme      ağ, aynı verileri kullanan doğrusal modelin (AR2+hepsi) hatasını düzeltmeyi öğrenir
Düzen 09_convlstm_ablation.py ile aynıdır: 0,125° ızgara, 12 aylık pencere, 2015 sonuna kadar eğitim, son 36 başlangıç
ayı doğrulama. Hatalar özgün hücrelerde hesaplanır. Bütün girdiler tahminin yapıldığı ayda ya da öncesinde ölçülmüştür.
"""

import argparse
import os
from glob import glob

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xarray as xr
from scipy.spatial import cKDTree

from karadeniz.convlstm import ConvLSTM
from karadeniz.data import fully_valid, load_sla, time_axes
from karadeniz.drivers import FLOWS, load_water
from karadeniz.forecast import HORIZONS, ar_predict, block_bootstrap, fit_base

WIN = 12
PENALTIES = (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 10.0)
BOXES = {"guneybati": (41.1, 42.2, 28, 30.5), "bati": (42, 45.2, 28, 34), "dogu": (41, 45, 34, 42)}

ap = argparse.ArgumentParser()
ap.add_argument("--nc", default="data/yeni_altimetri_verisi.nc", help="altimetri NetCDF dosyası")
ap.add_argument("--drivers", default="data/karadeniz_veri", help="30_fetch_drivers.py çıktı klasörü")
ap.add_argument("--oisst", default="data/oisst_v21", help="yıllık günlük OISST dosyalarının klasörü")
ap.add_argument("--out", default="results")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--patience", type=int, default=6)
ap.add_argument("--val-months", type=int, default=36)
ap.add_argument("--filters", type=int, default=16)
ap.add_argument("--train-end", type=int, default=2015)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

sst = []
for f in sorted(glob(f"{a.oisst}/*.nc")):
    x = xr.open_dataset(f)["sst"].squeeze(drop=True).resample(time="MS").mean().load()
    sst.append(x.rename({k: v for k, v in {"lat": "latitude", "lon": "longitude"}.items() if k in x.dims}))
sst = xr.concat(sst, "time")
wind = xr.open_dataset(f"{a.drivers}/ruzgar_aylik.nc").load()
salt = xr.open_dataset(f"{a.drivers}/tuzluluk_zos_aylik.nc").so.load()
water = load_water(f"{a.drivers}/su_dengesi.csv")

da = load_sla(a.nc)
t = pd.DatetimeIndex(da.time.values)
for other in (sst.time.values, wind.time.values, salt.time.values, water.index):
    t = t.intersection(pd.DatetimeIndex(other))
da = da.sel(time=t)
tyear, months = time_axes(da)
n0, T = int((t.year <= a.train_end).sum()), len(t)
full = fully_valid(da)
Y = 100 * da.values[:, full].astype(float)
R = Y - fit_base(Y, tyear, months, n0)
scale = R[:n0].std()
row, col = np.nonzero(full)
Hc, Wc = -(-da.shape[1] // 2), -(-da.shape[2] // 2)
coarse = (row // 2) * Wc + col // 2
count = np.bincount(coarse, minlength=Hc * Wc)
sea = torch.tensor((count > 0).reshape(Hc, Wc).astype(np.float32))


def to_coarse(V):
    s = np.stack([np.bincount(coarse, v, minlength=Hc * Wc) for v in V])
    return (s / np.maximum(count, 1)).reshape(-1, Hc, Wc).astype(np.float32)


def standard(x, trend):
    """Mevsim (ve istenirse trend) ve ölçek yalnızca eğitim aylarından."""
    r = x - fit_base(x, tyear, months, n0, trend=trend)
    return r / r[:n0].std()


def on_cells(x):
    """Her altimetri hücresine, haritanın bütün aylarda dolu en yakın hücresi."""
    x = x.sel(time=t).transpose("time", "latitude", "longitude")
    V = x.to_numpy().reshape(len(t), -1).astype(float)
    ok = np.isfinite(V).all(0)
    LON, LAT = np.meshgrid(x.longitude.values, x.latitude.values)
    source = np.column_stack([LAT.ravel(), 0.73 * LON.ravel()])[ok]  # cos(43°)
    _, i = cKDTree(source).query(np.column_stack([da.latitude.values[row], 0.73 * da.longitude.values[col]]))
    return V[:, ok][:, i]


fields = {
    "tauuo": standard(on_cells(wind.tauuo), False),
    "tauvo": standard(on_cells(wind.tauvo), False),
    "sst": standard(on_cells(sst), True),
    "so": standard(on_cells(salt), True),
}
series = {c: standard(water[c].reindex(t).interpolate().to_numpy()[:, None], False) for c in FLOWS}
extra = [to_coarse(v) for v in fields.values()] + [to_coarse(np.broadcast_to(v, Y.shape)) for v in series.values()]
extra = np.stack(extra, 1)
lat, lon = da.latitude.values[row], da.longitude.values[col]
linear_inputs = [v[:, 0] for v in series.values()]
for a0, a1, o0, o1 in BOXES.values():
    m = (lat >= a0) & (lat <= a1) & (lon >= o0) & (lon <= o1)
    linear_inputs += [standard(v[:, m].mean(1)[:, None], False)[:, 0] for v in fields.values()]
linear_inputs = np.stack(linear_inputs, -1)


def ridge(s, o, h, cells, penalty):
    """s aylarında öğrenip o aylarından tahmin eder; AR(2) terimleri cezasızdır."""
    F = np.concatenate([linear_inputs, np.r_[linear_inputs[:1] * 0, linear_inputs[:-1]]], 1)
    D = np.diag([0.0, 0.0] + [penalty * len(s)] * F.shape[1])
    out = np.empty((len(o), len(cells)))
    for k, i in enumerate(cells):
        X = np.column_stack([R[s, i], R[s - 1, i], F[s]])
        c = np.linalg.solve(X.T @ X / scale**2 + D, X.T @ R[s + h, i] / scale**2)
        out[:, k] = np.column_stack([R[o, i], R[o - 1, i], F[o]]) @ c
    return out


def linear_predict(origins, h):
    """AR(2) + bütün verilerin bu ayki ve geçen ayki değerleri. Ceza, eğitimin son aylarında seçilir."""
    o = np.arange(n0 - h - a.val_months, n0 - h)
    some = np.arange(0, R.shape[1], 25)
    trial = [np.mean((R[o + h][:, some] - ridge(np.arange(1, o[0] + 1 - h), o, h, some, p)) ** 2) for p in PENALTIES]
    best = PENALTIES[int(np.argmin(trial))]
    print(f"dogrusal model, {h} ay: ceza {best}", flush=True)
    return ridge(np.arange(1, n0 - h), origins, h, np.arange(R.shape[1]), best)


last = n0 - 1 - max(HORIZONS)
val_start = last - a.val_months + 1
train_o, val_o = np.arange(WIN - 1, val_start), np.arange(val_start, last + 1)
test_o = np.arange(n0 - max(HORIZONS), T - min(HORIZONS))
G = to_coarse(R / scale)


def network(target, channels, seed, tag):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ConvLSTM(2 + (channels.shape[1] if channels is not None else 0), a.filters, len(HORIZONS))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    def forward(o):
        parts = [torch.tensor(np.stack([G[i - WIN + 1 : i + 1] for i in o]))[:, :, None]]
        parts.append(sea.expand(len(o), WIN, 1, Hc, Wc))
        if channels is not None:
            parts.append(torch.tensor(np.stack([channels[i - WIN + 1 : i + 1] for i in o])))
        return model(torch.cat(parts, 2))

    def loss_of(o):
        e = ((forward(o) - torch.tensor(target[o])) ** 2) * sea
        return e.sum() / (sea.sum() * len(o) * len(HORIZONS))

    best, bad, state = np.inf, 0, None
    for ep in range(a.epochs):
        model.train()
        order = rng.permutation(train_o)
        for i in range(0, len(order), 8):
            opt.zero_grad()
            loss_of(order[i : i + 8]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            v = np.mean([loss_of(val_o[i : i + 12]).item() for i in range(0, len(val_o), 12)])
        if v < best - 1e-4:
            best, bad, state = v, 0, {k: x.clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
        print(f"{tag} tohum {seed} tur {ep + 1} dogrulama {v:.4f}", flush=True)
        if bad >= a.patience:
            break
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        return np.concatenate([forward(test_o[i : i + 8]).numpy() for i in range(0, len(test_o), 8)])


every = np.arange(1, T)
linear = {h: np.vstack([np.zeros((1, R.shape[1])), linear_predict(every, h)]) for h in HORIZONS}
nets = {}
for name, channels in {"ConvLSTM": None, "ConvLSTM+hepsi": extra, "dogrusal+duzeltme": extra}.items():
    target = np.zeros((T, len(HORIZONS), Hc, Wc), np.float32)
    for j, h in enumerate(HORIZONS):
        target[: T - h, j] = G[h:] - (to_coarse(linear[h][: T - h] / scale) if name.startswith("dog") else 0)
    nets[name] = [network(target, channels, s, name) for s in range(a.seeds)]

rows, goal = [], np.arange(n0, T)
for j, h in enumerate(HORIZONS):
    o = goal - h
    P = {"AR2": ar_predict(R, o, n0, h), "AR2+hepsi": linear[h][o]}
    for name, runs in nets.items():
        members = [p[o - test_o[0], j].reshape(len(o), -1)[:, coarse] * scale for p in runs]
        shift = linear[h][o] if name.startswith("dog") else 0
        P[name] = np.mean(members, 0) + shift
        P |= {f"{name} [tohum {s}]": m + shift for s, m in enumerate(members)}
    E = {k: ((R[goal] - p) ** 2).mean(1) for k, p in P.items()}
    for k, e in E.items():
        g = block_bootstrap(E["AR2"], e) if k != "AR2" else (0.0, 0.0, 0.0)
        c = block_bootstrap(E["ConvLSTM"], e) if k == "ConvLSTM+hepsi" else (np.nan,) * 3
        d = block_bootstrap(E["AR2+hepsi"], e) if k == "dogrusal+duzeltme" else (np.nan,) * 3
        rows.append((h, k, np.sqrt(e.mean()), *g, *(c if k == "ConvLSTM+hepsi" else d)))
cols = [
    "ufuk_ay",
    "model",
    "rmse_cm",
    "azalma_AR2",
    "alt95",
    "ust95",
    "azalma_eslenik",
    "eslenik_alt95",
    "eslenik_ust95",
]
tab = pd.DataFrame(rows, columns=cols).round(2)
tab.to_csv(f"{a.out}/convlstm_all_inputs.csv", index=False)
print(f"test {t[n0]:%Y-%m} - {t[-1]:%Y-%m}\n" + tab.to_string(index=False))
