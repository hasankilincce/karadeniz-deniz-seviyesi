"""Referans modeller (havza ortalaması): süreklilik, mevsimsel naif, trend+mevsim, AR(2)-direct.
Egitim: <= 2015, test: 2016 sonrası. Hata: RMSE (cm). Eğitim katsayıları yalnızca eğitim döneminden gelir."""

import argparse

import numpy as np
import pandas as pd

from karadeniz.data import load_sla
from karadeniz.regions import weighted_mean_series
from karadeniz.trend import design

HORIZONS = (1, 3, 6, 12)


def evaluate(y, tyear, months, train_n):
    X = design(tyear, months)
    B = np.linalg.lstsq(X[:train_n], y[:train_n], rcond=None)[0]
    base = X @ B
    r = y - base
    n = len(y)
    res = {}
    for h in HORIZONS:
        t = np.arange(1, train_n - h)
        x1, x2, yy = r[t], r[t - 1], r[t + h]
        A = np.array([[x1 @ x1, x1 @ x2], [x1 @ x2, x2 @ x2]])
        c = np.linalg.solve(A, [x1 @ yy, x2 @ yy])
        tg = np.arange(train_n, n)
        og = tg - h
        preds = {
            "persistence": y[og],
            "seasonal naive": y[tg - 12],
            "trend+season": base[tg],
            "AR2 (trend+season uzerine)": base[tg] + c[0] * r[og] + c[1] * r[og - 1],
        }
        for k, p in preds.items():
            res.setdefault(k, {})[h] = 100 * np.sqrt(np.mean((y[tg] - p) ** 2))
    return pd.DataFrame(res).T.round(2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--nc", help="altimetri NetCDF dosyası")
    g.add_argument("--csv", help="tek sütunlu aylık seri (m); ilk satır başlık")
    ap.add_argument("--start", default="1993-01")
    ap.add_argument("--train-end", default="2015-12")
    a = ap.parse_args()
    if a.nc:
        da = load_sla(a.nc)
        y, _ = weighted_mean_series(da, np.ones(da.shape[1:], bool))
        idx = pd.DatetimeIndex(da.time.values)
    else:
        y = pd.read_csv(a.csv).iloc[:, -1].to_numpy(float)
        idx = pd.date_range(a.start, periods=len(y), freq="MS")
    tyear, months = (idx.year + (idx.month - 1) / 12).to_numpy(), idx.month.to_numpy()
    train_n = int((idx <= pd.Timestamp(a.train_end) + pd.offsets.MonthEnd(0)).sum())
    print(f"n={len(y)}, egitim={train_n}, test={len(y) - train_n} ay; std={100 * y.std():.1f} cm")
    print("RMSE (cm), ufuk (ay):")
    print(evaluate(y, tyear, months, train_n).rename_axis("model").to_string())
