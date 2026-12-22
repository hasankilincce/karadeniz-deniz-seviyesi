"""
ConvLSTM ile 1/3/6/12 ay ilerisi harita tahmini (kalıntı üzerinde).
 1) Her hücre için trend+mevsim YALNIZCA eğitim döneminden (<=2015) fit edilir.
 2) Kalıntı haritaları (son 12 ay) -> ConvLSTM -> t+1, t+3, t+6, t+12 kalıntıları (direct, tek model).
 3) Tahmin = trend+mevsim + kalıntı tahmini. Referanslar: trend+mevsim, süreklilik, hücre bazlı AR(2).
Çalıştırma:  python scripts/04_convlstm.py --epochs 40 --seeds 3
Gerekli: pip install torch
"""

import argparse
import os
import time

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from karadeniz.data import fully_valid, load_sla, time_axes
from karadeniz.trend import design

HS = (1, 3, 6, 12)
WIN = 12

ap = argparse.ArgumentParser()
ap.add_argument("--nc", default="data/yeni_altimetri_verisi.nc", help="altimetri NetCDF dosyası")
ap.add_argument("--out", default="results")
ap.add_argument("--train-end", default="2015-12")
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--filters", type=int, default=16)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument(
    "--final", action="store_true", help="tüm veriyle yeniden eğit, Nisan 2026 sonrası 1/3/6/12 ay tahmini üret"
)
ap.add_argument("--patience", type=int, default=8)
ap.add_argument("--val-months", type=int, default=36)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.set_num_threads(os.cpu_count() or 4)


class Cell(nn.Module):
    def __init__(s, cin, ch, k=3):
        super().__init__()
        s.ch = ch
        s.conv = nn.Conv2d(cin + ch, 4 * ch, k, padding=k // 2)

    def forward(s, x, st):
        h, c = st
        i, f, o, g = torch.chunk(s.conv(torch.cat([x, h], 1)), 4, 1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        return torch.sigmoid(o) * torch.tanh(c), c


class ConvLSTM(nn.Module):
    def __init__(s, cin, ch, nout, layers=2):
        super().__init__()
        s.cells = nn.ModuleList([Cell(cin if l == 0 else ch, ch) for l in range(layers)])
        s.drop = nn.Dropout2d(0.1)
        s.head = nn.Conv2d(ch, nout, 1)

    def forward(s, x):  # (B,T,C,H,W)
        B, T, _, H, W = x.shape
        st = [(x.new_zeros(B, c.ch, H, W), x.new_zeros(B, c.ch, H, W)) for c in s.cells]
        for t in range(T):
            inp = x[:, t]
            for l, c in enumerate(s.cells):
                st[l] = c(inp, st[l])
                inp = st[l][0]
        return s.head(s.drop(inp))


# ---------------- veri ----------------
da = load_sla(a.nc)
tyear, months = time_axes(da)
T, H, W = da.shape
idx = pd.DatetimeIndex(da.time.values)
train_n = int((idx <= pd.Timestamp(a.train_end) + pd.offsets.MonthEnd(0)).sum())
full = fully_valid(da)
sea = full.ravel()
Y = da.values.reshape(T, -1)[:, sea].astype(np.float64)

X = design(tyear, months)
B = np.linalg.lstsq(X[:train_n], Y[:train_n], rcond=None)[0]  # yalnızca eğitim
BASE = X @ B  # (T, Ns)
R = Y - BASE
scale = R[:train_n].std()


def to_grid(v, fill=0.0):
    g = np.full((v.shape[0], H * W), fill, dtype=np.float32)
    g[:, sea] = v
    return g.reshape(-1, H, W)


Rg = to_grid(R / scale)  # kara = 0
maskg = torch.tensor(full.astype(np.float32))  # (H,W)
chan_mask = maskg[None, None]


def batch(origins):
    xs = np.stack([Rg[o - WIN + 1 : o + 1] for o in origins])  # (B,12,H,W)
    xs = torch.tensor(xs)[:, :, None]
    xs = torch.cat([xs, chan_mask.expand(len(origins), WIN, 1, H, W)], 2)
    return xs


def targets(origins):
    return torch.tensor(np.stack([[Rg[o + h] for h in HS] for o in origins]))  # (B,4,H,W)


last_tr = train_n - 1 - max(HS)
val_start = last_tr - a.val_months + 1
tr_orig = np.arange(WIN - 1, val_start)
va_orig = np.arange(val_start, last_tr + 1)
print(
    f"ızgara {H}x{W}, deniz hücresi {sea.sum()}, eğitim/doğrulama/test ay: {train_n}/{a.val_months}/{T - train_n}; "
    f"örnek: {len(tr_orig)} eğitim, {len(va_orig)} doğrulama"
)


def mloss(p, y):
    return (((p - y) ** 2) * maskg).sum() / (maskg.sum() * p.shape[0] * p.shape[1])


def run_epoch(model, orig, opt=None, shuffle=False):
    model.train(opt is not None)
    tot = 0
    o = np.random.permutation(orig) if shuffle else orig
    with torch.set_grad_enabled(opt is not None):
        for i in range(0, len(o), a.batch):
            ob = o[i : i + a.batch]
            loss = mloss(model(batch(ob)), targets(ob))
            if opt:
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            tot += loss.item() * len(ob)
    return tot / len(o)


# test: hedef ayı test döneminde olan her başlangıç ayı (girdi gözlem, ağırlıklar eğitimden)
te_orig = np.arange(train_n - max(HS), T - min(HS))
preds_all = []
for seed in range(a.seeds):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ConvLSTM(2, a.filters, len(HS))
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    best, bad, state = 1e9, 0, None
    for ep in range(a.epochs):
        t0 = time.time()
        tl = run_epoch(model, tr_orig, opt, True)
        vl = run_epoch(model, va_orig)
        print(f"seed {seed} ep {ep + 1:02d}  train {tl:.4f}  val {vl:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        if vl < best - 1e-4:
            best, bad, state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(state)
    model.eval()
    P = []
    with torch.no_grad():
        for i in range(0, len(te_orig), a.batch):
            P.append(model(batch(te_orig[i : i + a.batch])).numpy())
    preds_all.append(np.concatenate(P))
P = np.mean(preds_all, 0)  # (nO,4,H,W) normalize kalıntı
Pm = P.reshape(len(te_orig), len(HS), -1)[:, :, sea] * scale  # metre, (nO,4,Ns)


# ---------------- değerlendirme ----------------
def ar2_coef(h):
    t = np.arange(1, train_n - h)
    x1, x2, yy = R[t], R[t - 1], R[t + h]
    s11, s12, s22 = (x1 * x1).sum(0), (x1 * x2).sum(0), (x2 * x2).sum(0)
    d = s11 * s22 - s12**2
    return (s22 * (x1 * yy).sum(0) - s12 * (x2 * yy).sum(0)) / d, (s11 * (x2 * yy).sum(0) - s12 * (x1 * yy).sum(0)) / d


rm = {k: {} for k in ("ConvLSTM", "trend+season", "persistence", "AR2")}
cells = {k: {} for k in rm}
for j, h in enumerate(HS):
    sel = np.array([(o + h >= train_n) and (o + h < T) for o in te_orig])
    og, tg = te_orig[sel], te_orig[sel] + h
    c1, c2 = ar2_coef(h)
    pr = {
        "ConvLSTM": BASE[tg] + Pm[sel, j],
        "trend+season": BASE[tg],
        "persistence": Y[og],
        "AR2": BASE[tg] + c1 * R[og] + c2 * R[og - 1],
    }
    for k, p in pr.items():
        e2 = (Y[tg] - p) ** 2
        cells[k][h] = np.sqrt(e2.mean(0))
        rm[k][h] = 100 * np.sqrt(e2.mean())
tab = pd.DataFrame(rm).T.round(2)
print("\nRMSE (cm), tüm hücreler, test dönemi, ufuk (ay):")
print(tab.to_string())
tab.to_csv(f"{a.out}/convlstm_rmse.csv")

fig, axs = plt.subplots(2, 4, figsize=(18, 6.5))
lat, lon = da.latitude.values, da.longitude.values
for row, ref in enumerate(("trend+season", "AR2")):
    for j, h in enumerate(HS):
        skill = 1 - cells["ConvLSTM"][h] / cells[ref][h]
        g = np.full(H * W, np.nan)
        g[sea] = skill
        m = axs[row, j].pcolormesh(lon, lat, g.reshape(H, W), cmap="RdBu", vmin=-0.3, vmax=0.3, shading="nearest")
        axs[row, j].set_title(f"{h} mo: skill vs {ref}")
        axs[row, j].set_aspect(1 / np.cos(np.deg2rad(44)))
fig.colorbar(m, ax=axs, shrink=0.6, label="1 - RMSE_model/RMSE_reference (>0: ConvLSTM better)")
fig.savefig(f"{a.out}/skill_maps.png", dpi=150, bbox_inches="tight")
np.savez_compressed(
    f"{a.out}/convlstm_cell_rmse.npz", sea=sea, H=H, W=W, **{f"{k}_h{h}": cells[k][h] for k in cells for h in HS}
)
print("Yazıldı:", a.out)


# ---------------- FINAL: tüm veriyle yeniden eğit, gelecek 1/3/6/12 ay ----------------
if a.final:
    print("\n== FINAL: tüm veriyle yeniden eğitim ==")
    Xf = design(tyear, months)
    Bf = np.linalg.lstsq(Xf, Y, rcond=None)[0]
    Rf = Y - Xf @ Bf
    scale_f = Rf.std()
    Rg = to_grid(Rf / scale_f)  # batch() bu global diziyi kullanır
    last = T - 1 - max(HS)
    va = np.arange(last - a.val_months + 1, last + 1)
    tr = np.arange(WIN - 1, last - a.val_months + 1)
    # gelecek ay etiketleri
    fut = [idx[-1] + pd.DateOffset(months=h) for h in HS]
    outs = []
    for seed in range(a.seeds):
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = ConvLSTM(2, a.filters, len(HS))
        opt = torch.optim.Adam(model.parameters(), lr=a.lr)
        best, bad, state = 1e9, 0, None
        for ep in range(a.epochs):
            tl = run_epoch(model, tr, opt, True)
            vl = run_epoch(model, va)
            print(f"final seed {seed} ep {ep + 1:02d} train {tl:.4f} val {vl:.4f}", flush=True)
            if vl < best - 1e-4:
                best, bad, state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= a.patience:
                    break
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            outs.append(model(batch(np.array([T - 1]))).numpy()[0])
    resid = np.mean(outs, 0).reshape(len(HS), -1)[:, sea] * scale_f  # (4,Ns) metre
    fut_store = {}
    rows, fig, axs = [], *plt.subplots(1, 4, figsize=(18, 3.8))
    lat, lon = da.latitude.values, da.longitude.values
    for j, h in enumerate(HS):
        ty_f = np.array([fut[j].year + (fut[j].month - 1) / 12])
        mo_f = np.array([fut[j].month])
        fc = (design(ty_f, mo_f) @ Bf)[0] + resid[j]  # tahmin (m)
        fut_store[f"fc_h{h}"] = fc
        g = np.full(H * W, np.nan)
        g[sea] = fc
        m = axs[j].pcolormesh(lon, lat, g.reshape(H, W), cmap="RdYlBu_r", shading="nearest")
        axs[j].set_title(f"{fut[j]:%Y-%m} (+{h} mo)")
        axs[j].set_aspect(1 / np.cos(np.deg2rad(44)))
        fig.colorbar(m, ax=axs[j], shrink=0.8, label="SLA (m)")
        rows.append(
            dict(
                ay=f"{fut[j]:%Y-%m}",
                ufuk_ay=h,
                havza_ort_tahmin_m=float(np.average(fc)),
                min_m=float(fc.min()),
                max_m=float(fc.max()),
            )
        )
    np.savez_compressed(
        f"{a.out}/convlstm_future_cells.npz",
        sea=sea,
        H=H,
        W=W,
        dates=np.array([f"{d:%Y-%m}" for d in fut]),
        **fut_store,
    )
    pd.DataFrame(rows).round(3).to_csv(f"{a.out}/convlstm_future_summary.csv", index=False)
    fig.savefig(f"{a.out}/convlstm_future_maps.png", dpi=150, bbox_inches="tight")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
