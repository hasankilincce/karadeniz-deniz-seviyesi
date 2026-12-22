"""
ConvLSTM'in hangi parçası işe yarıyor? Her varyantta tek bir şey değişir:
  temel        04_convlstm.py ile aynı düzen (kalıntı, 3x3 komşuluk)
  komsusuz     1x1 çekirdek: her hücre yalnızca kendi geçmişini görür
  ham          trend ve mevsim çıkarılmaz, yalnızca hücre ortalaması çıkarılır
  ar2_uzerine  ağ, AR(2)'nin hatasını düzeltmeyi öğrenir
İki varyant hava verisi ister (önce 11_fetch_era5.py) ve yalnızca --variants ile adı verilince çalışır:
  hava          ağ, son 12 ayın rüzgâr, basınç ve yağışını da girdi olarak görür
  hava_uzerine  ağ, hava verili AR(2)'nin hatasını düzeltmeyi öğrenir; girdisi "hava" ile aynıdır
Ağ, süreyi kısaltmak için 0,125 derecelik ızgarada (2x2 hücre ortalaması) eğitilir; hata özgün 0,0625
derecelik hücrelerde hesaplanır. Çıktı: her varyant için test aylarının ortalama kare hatası (ablation_convlstm_monthly.csv; hava
varyantları weather_convlstm_monthly.csv).
Çalıştırma:  python scripts/09_convlstm_ablation.py --variants temel komsusuz --seeds 3
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from karadeniz.convlstm import ConvLSTM
from karadeniz.data import fully_valid, load_sla, time_axes
from karadeniz.forecast import HORIZONS, ar_predict, fit_base
from karadeniz.weather import ALL, GROUPS, Weather, weather_predict

WIN = 12
VARIANTS = ("temel", "komsusuz", "ham", "ar2_uzerine")
WEATHER_VARIANTS = ("hava", "hava_uzerine")

ap = argparse.ArgumentParser()
ap.add_argument("--nc", default="data/yeni_altimetri_verisi.nc")
ap.add_argument("--era5", default="data", help="ERA5 dosyalarının klasörü (hava varyantları)")
ap.add_argument("--out", default="results")
ap.add_argument("--variants", nargs="+", choices=VARIANTS + WEATHER_VARIANTS, default=VARIANTS)
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--train-end", default="2015-12")
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--patience", type=int, default=8)
ap.add_argument("--val-months", type=int, default=36)
ap.add_argument("--filters", type=int, default=16)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.set_num_threads(a.threads)

da = load_sla(a.nc)
tyear, months = time_axes(da)
idx = pd.DatetimeIndex(da.time.values)
T, H, W = da.shape
train_n = int((idx <= pd.Timestamp(a.train_end) + pd.offsets.MonthEnd(0)).sum())
full = fully_valid(da)
Y = da.values[:, full].astype(np.float64)

# özgün deniz hücresi -> kaba hücre
Hc, Wc = -(-H // 2), -(-W // 2)
row, col = np.nonzero(full)
coarse = (row // 2) * Wc + col // 2
count = np.bincount(coarse, minlength=Hc * Wc)
sea_c = (count > 0).reshape(Hc, Wc)


def to_coarse(V):
    s = np.stack([np.bincount(coarse, v, minlength=Hc * Wc) for v in V])
    return (s / np.maximum(count, 1)).reshape(-1, Hc, Wc).astype(np.float32)


mask = torch.tensor(sea_c.astype(np.float32))
last_tr = train_n - 1 - max(HORIZONS)
val_start = last_tr - a.val_months + 1
tr_orig, va_orig = np.arange(WIN - 1, val_start), np.arange(val_start, last_tr + 1)
te_orig = np.arange(train_n - max(HORIZONS), T - min(HORIZONS))


def train_predict(G, target, kernel, seed, tag, extra=None):
    """G: (T,Hc,Wc) girdi; extra: (T,C,Hc,Wc) ek girdi kanalları; target: (T,4,Hc,Wc), satır başlangıç ayı. Test başlangıçları için tahmin döner."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ConvLSTM(2 if extra is None else 2 + extra.shape[1], a.filters, len(HORIZONS), k=kernel)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)

    def forward(o):
        x = torch.tensor(np.stack([G[i - WIN + 1 : i + 1] for i in o]))[:, :, None]
        parts = [x, mask.expand(len(o), WIN, 1, Hc, Wc)]
        if extra is not None:
            parts.append(torch.tensor(np.stack([extra[i - WIN + 1 : i + 1] for i in o])))
        return model(torch.cat(parts, 2))

    def epoch(orig, train):
        model.train(train)
        total = 0.0
        with torch.set_grad_enabled(train):
            for i in range(0, len(orig), a.batch):
                o = orig[i : i + a.batch]
                p = forward(o)
                loss = (((p - torch.tensor(target[o])) ** 2) * mask).sum() / (mask.sum() * p.shape[0] * p.shape[1])
                if train:
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                total += loss.item() * len(o)
        return total / len(orig)

    best, bad, state = np.inf, 0, None
    for ep in range(a.epochs):
        t0 = time.time()
        tl, vl = epoch(np.random.permutation(tr_orig), True), epoch(va_orig, False)
        print(f"{tag} s{seed} ep {ep + 1:02d} train {tl:.4f} val {vl:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if vl < best - 1e-4:
            best, bad, state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        return np.concatenate([forward(te_orig[i : i + a.batch]).numpy() for i in range(0, len(te_orig), a.batch)])


base = fit_base(Y, tyear, months, train_n)
R = Y - base
origins = np.arange(WIN - 1, T)
ar2 = {}
for h in HORIZONS:
    ar2[h] = np.zeros_like(R)
    ar2[h][origins] = ar_predict(R, origins, train_n, h)

extra, linear = None, {}
if set(a.variants) & set(WEATHER_VARIANTS):
    air = Weather(
        a.era5, idx, tyear, months, da.latitude.values[row].astype(float), da.longitude.values[col].astype(float)
    ).anomalies(train_n)
    maps = [air[g][..., k] for g in ("wind", "msl", "rain") for k in range(air[g].shape[-1])]
    extra = np.stack([to_coarse(np.broadcast_to(m, Y.shape)) for m in maps], 1)
    for h in HORIZONS:
        linear[h] = np.zeros_like(R)
        linear[h][origins] = weather_predict(R, air, GROUPS[ALL], origins, train_n, h, "geçmiş", a.val_months)[0]
corrects = {"ar2_uzerine": ar2, "hava_uzerine": linear}

rows = []
for name in a.variants:
    mean_only = name == "ham"
    B = fit_base(Y, tyear, months, train_n, trend=False, season=False) if mean_only else base
    S = Y - B
    scale = S[:train_n].std()
    G = to_coarse(S / scale)
    target = np.zeros((T, len(HORIZONS), Hc, Wc), np.float32)
    for j, h in enumerate(HORIZONS):
        target[: T - h, j] = G[h:]
        if name in corrects:
            target[:, j] -= to_coarse(corrects[name][h] / scale)
    channels = extra if name in WEATHER_VARIANTS else None
    preds = [train_predict(G, target, 1 if name == "komsusuz" else 3, s, name, channels) for s in range(a.seeds)]
    members = {**{str(s): p for s, p in enumerate(preds)}, "ortalama": np.mean(preds, 0)}
    for member, P in members.items():
        for j, h in enumerate(HORIZONS):
            tg = np.arange(train_n, T)
            og = tg - h
            p = P[og - te_orig[0], j].reshape(len(tg), -1)[:, coarse] * scale
            if name in corrects:
                p = p + corrects[name][h][og]
            out = {name: B[tg] + p}
            if name == "temel":
                out["temel_ar2_ortalamasi"] = base[tg] + (p + ar2[h][og]) / 2
            for key, f in out.items():
                for d, m in zip(idx[tg], ((Y[tg] - f) ** 2).mean(1)):
                    rows.append((key, member, h, f"{d:%Y-%m}", 1e4 * m))

tab = pd.DataFrame(rows, columns=["model", "tohum", "ufuk_ay", "ay", "mse_cm2"])
is_weather = tab.model.isin(WEATHER_VARIANTS)
for file, part in (("ablation_convlstm_monthly", tab[~is_weather]), ("weather_convlstm_monthly", tab[is_weather])):
    path = f"{a.out}/{file}.csv"
    if part.empty:
        continue
    if os.path.exists(path):  # başka varyantların önceki sonuçları kalsın
        old = pd.read_csv(path, dtype={"tohum": str})
        part = pd.concat([old[~old.model.isin(part.model.unique())], part])
    part.round(4).to_csv(path, index=False)
print(np.sqrt(tab.groupby(["model", "tohum", "ufuk_ay"]).mse_cm2.mean()).unstack().round(2).to_string())
