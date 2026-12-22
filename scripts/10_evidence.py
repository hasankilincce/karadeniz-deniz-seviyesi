"""
Tahminde ne işe yarıyor, ne yaramıyor? Bütün yöntemler aynı hücreler ve aynı test ayları (2016-01..2026-04)
üzerinde karşılaştırılır; her fark 12 aylık eşli blok bootstrap ile sınanır.
Önce 09_convlstm_ablation.py çalıştırılmışsa ConvLSTM varyantları da tabloya girer.
Çıktılar: evidence_rmse.csv, evidence_steps.csv, evidence_folds.csv
Çalıştırma:  python scripts/10_evidence.py
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from karadeniz.data import fully_valid, load_sla, time_axes
from karadeniz.forecast import HORIZONS, ar_predict, block_bootstrap, fit_base

ap = argparse.ArgumentParser()
ap.add_argument("--nc", default="data/yeni_altimetri_verisi.nc")
ap.add_argument("--out", default="results")
ap.add_argument("--train-end", default="2015-12")
ap.add_argument("--val-months", type=int, default=36)
ap.add_argument("--rows", type=int, default=400_000, help="ağaç modelinin eğitim satırı sayısı")
ap.add_argument("--boot", type=int, default=5000)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

da = load_sla(a.nc)
tyear, months = time_axes(da)
idx = pd.DatetimeIndex(da.time.values)
full = fully_valid(da)
Y = da.values[:, full].astype(np.float64) * 100  # cm
T, N = Y.shape
LON, LAT = np.meshgrid(da.longitude.values, da.latitude.values)
lon, lat = LON[full], LAT[full]


def n_until(date):
    return int((idx <= pd.Timestamp(date) + pd.offsets.MonthEnd(0)).sum())


def eof_predict(R, train_n, h, og):
    """Haritayı EOF'lara indirger, son iki ayın katsayılarından ridge regresyonla tahmin eder.
    EOF sayısı ve ceza, eğitim döneminin son `val_months` başlangıç ayında seçilir."""

    def fit(n_fit, k, lam, origins):
        V = np.linalg.svd(R[:n_fit], full_matrices=False)[2][:k]
        Z = R @ V.T
        t = np.arange(1, n_fit - h)
        F = np.hstack([Z[t], Z[t - 1]])
        C = np.linalg.solve(F.T @ F + lam * np.trace(F.T @ F) / F.shape[1] * np.eye(2 * k), F.T @ Z[t + h])
        return np.hstack([Z[origins], Z[origins - 1]]) @ C @ V

    va = np.arange(train_n - h - a.val_months, train_n - h)
    n_fit = va[0] + 1
    grid = [(k, lam) for k in (1, 3, 5, 10, 20) for lam in (0.01, 0.1, 1, 10)]
    best = min(grid, key=lambda g: np.mean((R[va + h] - fit(n_fit, *g, va)) ** 2))
    return fit(train_n, *best, og), best


def tree_predict(R, train_n, h, og):
    """Gradyan artırmalı ağaçlar: hücrenin son 6 ayı, havza ortalamasının son 3 ayı, konum ve hedef ay."""
    basin = R.mean(1)

    def features(t, c):
        cols = [R[t - k, c] for k in range(6)] + [basin[t - k] for k in range(3)]
        return np.column_stack(cols + [lat[c], lon[c], months[(t + h) % 12]])

    rng = np.random.default_rng(0)
    t, c = rng.integers(5, train_n - h, a.rows), rng.integers(0, N, a.rows)
    m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, min_samples_leaf=200, random_state=0)
    m.fit(features(t, c), R[t + h, c])
    cells = np.arange(N)
    return np.stack([m.predict(features(np.full(N, o), cells)) for o in og])


# ---------------- ana karşılaştırma ----------------
train_n = n_until(a.train_end)
tg = np.arange(train_n, T)
bases = {
    "ortalama": fit_base(Y, tyear, months, train_n, trend=False, season=False),
    "ortalama+trend": fit_base(Y, tyear, months, train_n, season=False),
    "ortalama+mevsim": fit_base(Y, tyear, months, train_n, trend=False),
    "trend+mevsim": fit_base(Y, tyear, months, train_n),
}
base = bases["trend+mevsim"]
R = Y - base
Rn = Y - bases["ortalama+mevsim"]
Rraw = Y - bases["ortalama"]
mse = {}  # (model, ufuk) -> aylık ortalama kare hata
for h in HORIZONS:
    og = tg - h
    P = {k: b[tg] for k, b in bases.items()}
    P["süreklilik"] = Y[og]
    P["süreklilik (mevsim düzeltmeli)"] = base[tg] + R[og]
    for p in (1, 2, 3, 6, 12):
        P[f"AR({p})"] = base[tg] + ar_predict(R, og, train_n, h, order=p)
    P["AR(2), tüm hücreler ortak katsayı"] = base[tg] + ar_predict(R, og, train_n, h, pooled=True)
    P["AR(2), trend çıkarılmadan"] = bases["ortalama+mevsim"][tg] + ar_predict(Rn, og, train_n, h)
    P["AR(2), trend ve mevsim çıkarılmadan"] = bases["ortalama"][tg] + ar_predict(Rraw, og, train_n, h)
    e, picked = eof_predict(R, train_n, h, og)
    P["EOF + ridge"] = base[tg] + e
    P["Gradyan artırmalı ağaç"] = base[tg] + tree_predict(R, train_n, h, og)
    print(f"ufuk {h}: EOF sayısı ve ceza {picked}", flush=True)
    for k, p in P.items():
        mse[k, h] = ((Y[tg] - p) ** 2).mean(1)
    bias = (Y[tg] - base[tg]).mean(0)
print(
    f"trend+mevsim test hatası: RMSE {np.sqrt(np.mean((Y[tg] - base[tg]) ** 2)):.2f} cm, "
    f"hücre ortalaması yanlılık {bias.mean():.2f} cm, yanlılık çıkınca {np.sqrt(np.mean((Y[tg] - base[tg] - bias) ** 2)):.2f}"
)

names = {
    "temel": "ConvLSTM",
    "komsusuz": "ConvLSTM, komşusuz (1x1)",
    "ham": "ConvLSTM, trend ve mevsim çıkarılmadan",
    "ar2_uzerine": "AR(2) + ConvLSTM düzeltmesi",
    "temel_ar2_ortalamasi": "AR(2) ile ConvLSTM ortalaması",
}
path = f"{a.out}/ablation_convlstm_monthly.csv"
has_net = os.path.exists(path)
if has_net:
    net = pd.read_csv(path, dtype={"tohum": str})
    for (m, s, h), g in net.groupby(["model", "tohum", "ufuk_ay"]):
        g = g.sort_values("ay")
        assert list(g.ay) == [f"{d:%Y-%m}" for d in idx[tg]], "ConvLSTM sonuçları başka test aylarına ait"
        mse[names[m] + ("" if s == "ortalama" else f" [tohum {s}]"), h] = g.mse_cm2.to_numpy()

rmse = pd.Series({k: np.sqrt(v.mean()) for k, v in mse.items()}).unstack()
order = list(dict.fromkeys(k for k, _ in mse))
rmse = rmse.loc[order].round(2).rename_axis("model")
rmse.to_csv(f"{a.out}/evidence_rmse.csv")
print("\nRMSE (cm), sütunlar ufuk (ay):\n" + rmse.to_string())

# ---------------- her adım tek başına ne kazandırıyor? ----------------
steps = [
    ("Mevsimi modellemek", "ortalama", "ortalama+mevsim"),
    ("Trendi eklemek", "ortalama+mevsim", "trend+mevsim"),
    ("Son ayların bilgisini eklemek (AR(2))", "trend+mevsim", "AR(2)"),
    ("AR(2)'den önce yalnızca trendi çıkarmak", "AR(2), trend çıkarılmadan", "AR(2)"),
    ("Bir yerine iki ay geriye bakmak", "AR(1)", "AR(2)"),
    ("İki yerine on iki ay geriye bakmak", "AR(2)", "AR(12)"),
    ("Hücreye özel katsayı", "AR(2), tüm hücreler ortak katsayı", "AR(2)"),
    ("AR(2)'den önce trend ve mevsimi çıkarmak", "AR(2), trend ve mevsim çıkarılmadan", "AR(2)"),
    ("EOF + ridge, AR(2) yerine", "AR(2)", "EOF + ridge"),
    ("Gradyan artırmalı ağaç, AR(2) yerine", "AR(2)", "Gradyan artırmalı ağaç"),
]
if has_net:
    steps += [
        ("ConvLSTM, trend+mevsim yerine", "trend+mevsim", "ConvLSTM"),
        ("ConvLSTM, AR(2) yerine", "AR(2)", "ConvLSTM"),
        ("ConvLSTM'de komşu hücreleri kullanmak", "ConvLSTM, komşusuz (1x1)", "ConvLSTM"),
        ("ConvLSTM'den önce trend ve mevsimi çıkarmak", "ConvLSTM, trend ve mevsim çıkarılmadan", "ConvLSTM"),
        ("ConvLSTM'i AR(2)'nin üstüne kurmak", "AR(2)", "AR(2) + ConvLSTM düzeltmesi"),
        ("AR(2) ile ConvLSTM'in ortalamasını almak", "AR(2)", "AR(2) ile ConvLSTM ortalaması"),
    ]
rows = []
for label, ref, new in steps:
    if (ref, 1) not in mse or (new, 1) not in mse:
        continue
    for h in HORIZONS:
        g, lo, hi = block_bootstrap(mse[ref, h], mse[new, h], n=a.boot)
        verdict = "işe yarıyor" if lo > 0 else "kötüleştiriyor" if hi < 0 else "fark kanıtlanamadı"
        rows.append((label, ref, new, h, g, lo, hi, verdict))
tab = pd.DataFrame(
    rows, columns=["adim", "referans", "yeni", "ufuk_ay", "rmse_azalmasi_yuzde", "alt95", "ust95", "sonuc"]
).round(2)
tab.to_csv(f"{a.out}/evidence_steps.csv", index=False)
print("\nAdımların katkısı:\n" + tab.drop(columns=["referans", "yeni"]).to_string(index=False))

# ---------------- sonuç seçilen test dönemine mi bağlı? ----------------
rows = []
for end, last in (("2005-12", "2010-12"), ("2010-12", "2015-12"), ("2015-12", "2020-12"), ("2020-12", "2026-04")):
    n0, n1 = n_until(end), n_until(last)
    t = np.arange(n0, n1)
    b = fit_base(Y, tyear, months, n0)
    r = Y - b
    flat = fit_base(Y, tyear, months, n0, trend=False)
    for h in HORIZONS:
        P = {
            "ortalama+mevsim": flat[t],
            "trend+mevsim": b[t],
            "süreklilik": Y[t - h],
            "AR(2)": b[t] + ar_predict(r, t - h, n0, h),
            "AR(2), trend çıkarılmadan": flat[t] + ar_predict(Y - flat, t - h, n0, h),
        }
        for k, p in P.items():
            rows.append((f"{idx[n0]:%Y-%m}..{idx[n1 - 1]:%Y-%m}", h, k, np.sqrt(np.mean((Y[t] - p) ** 2))))
folds = pd.DataFrame(rows, columns=["test_donemi", "ufuk_ay", "model", "rmse_cm"])
folds = folds.pivot(index=["test_donemi", "ufuk_ay"], columns="model", values="rmse_cm").round(2)
folds.to_csv(f"{a.out}/evidence_folds.csv")
print("\nFarklı test dönemleri, RMSE (cm):\n" + folds.to_string())
