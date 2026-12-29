"""Karadeniz ortalamasının 1, 3, 6 ve 12 ay sonrası: basit model, dış veriler ve LSTM; dört ayrı test döneminde.

Bütün modeller yalnızca tahminin yapıldığı aya kadarki verileri görür. Mevsim, trend, ölçek ve ceza eğitim aylarından
gelir. LSTM iki biçimde denenir: doğrudan tahmin ve doğrusal modelin hatasını düzeltme.
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xarray as xr

from karadeniz.data import load_sla
from karadeniz.drivers import FLOWS, basin_sla, load_water
from karadeniz.forecast import HORIZONS, block_bootstrap, fit_base

BOXES = {"guneybati": (41.1, 42.2, 28, 30.5), "bati": (42, 45.2, 28, 34), "dogu": (41, 45, 34, 42)}
LAND = ["era5_tp_mm_day", "era5_hurs_pct", "era5_swvl1_m3m3", "era5_ssrd_wm2", "era5_t2m_mean_K"]
PENALTIES = (1e-4, 1e-3, 3e-3, 1e-2, 0.03, 0.1, 0.3, 1, 3, 10)
WIN = 12

ap = argparse.ArgumentParser()
ap.add_argument("--nc", default="data/yeni_altimetri_verisi.nc", help="altimetri NetCDF dosyası")
ap.add_argument("--drivers", default="data/karadeniz_veri", help="30_fetch_drivers.py çıktı klasörü")
ap.add_argument("--ssp", default="data/blacksea_ml_basin_monthly_summary_1980_2100.parquet")
ap.add_argument("--out", default="results")
ap.add_argument("--starts", type=int, nargs="+", default=[2009, 2013, 2017, 2021], help="dörder yıllık test dönemleri")
ap.add_argument("--seeds", type=int, default=10)
ap.add_argument("--epochs", type=int, default=300)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.set_num_threads(2)

wind = xr.open_dataset(f"{a.drivers}/ruzgar_aylik.nc")
X = load_water(f"{a.drivers}/su_dengesi.csv")[FLOWS]
for v in ("tauuo", "tauvo"):
    for k, (y0, y1, x0, x1) in BOXES.items():
        box = wind[v].sel(latitude=slice(y0, y1), longitude=slice(x0, x1))
        X[f"{v}_{k}"] = box.mean(("latitude", "longitude")).to_series()
land = pd.read_parquet(a.ssp).query("scenario == 'ssp245'").set_index("date")[LAND]
X = X.join(land).loc[: str(a.starts[-1] + 3)].interpolate().dropna()
sla = basin_sla(load_sla(a.nc)).reindex(X.index)
t, year = X.index, X.index.year
frac, month = (year + (X.index.month - 0.5) / 12).to_numpy(), X.index.month.to_numpy()


def ridge(R, A, fit, use, h, penalty):
    F = np.column_stack([R, np.r_[0, R[:-1]], A, np.vstack([A[:1] * 0, A[:-1]])]) if A is not None else None
    F = np.column_stack([R, np.r_[0, R[:-1]]]) if A is None else F
    D = np.diag([0.0, 0.0] + [penalty * len(fit)] * (F.shape[1] - 2))
    return F[use] @ np.linalg.solve(F[fit].T @ F[fit] + D, F[fit].T @ R[fit + h])


def tuned(R, A, n, use, h):
    """Ceza, eğitimin son 36 ayında seçilir."""
    fit, val = np.arange(1, n - h), np.arange(n - h - 36, n - h)
    early = np.arange(1, val[0] + 1 - h)
    loss = [np.mean((R[val + h] - ridge(R, A, early, val, h, p)) ** 2) for p in PENALTIES]
    return ridge(R, A, fit, use, h, PENALTIES[int(np.argmin(loss))])


class Net(nn.Module):
    def __init__(self, k, size=16):
        super().__init__()
        self.lstm, self.head = nn.LSTM(k, size, batch_first=True), nn.Linear(size, len(HORIZONS))

    def forward(self, x):
        return self.head(self.lstm(x)[0][:, -1])


def lstm(inputs, target, n, use, seed):
    """Eğitimin son 36 başlangıcı erken durdurma içindir; dış girdisi olmayan ilk aylar kullanılmaz."""
    torch.manual_seed(seed)
    windows = torch.tensor(
        np.stack([inputs[i - WIN + 1 : i + 1] for i in range(WIN - 1, len(inputs))]), dtype=torch.float32
    )
    goal = torch.tensor(target, dtype=torch.float32)
    known = np.arange(WIN - 1, n - max(HORIZONS))
    fit, val = known[:-36], known[-36:]
    net = Net(inputs.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-3)
    best, bad, state = np.inf, 0, None
    for _ in range(a.epochs):
        net.train()
        opt.zero_grad()
        ((net(windows[fit - WIN + 1]) - goal[fit]) ** 2).mean().backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            v = ((net(windows[val - WIN + 1]) - goal[val]) ** 2).mean().item()
        if v < best - 1e-5:
            best, bad, state = v, 0, {k: x.clone() for k, x in net.state_dict().items()}
        elif (bad := bad + 1) > 30:
            break
    net.load_state_dict(state)
    with torch.no_grad():
        return net(windows[use - WIN + 1]).numpy()


errors = {}
for start in a.starts:
    n = int((year < start).sum())
    goal = np.flatnonzero((year >= start) & (year < start + 4))
    base = lambda v, trend: v - fit_base(v, frac, month, n, trend=trend)  # noqa: E731
    R = base(sla.to_numpy()[:, None], True)[:, 0]
    unit = R[:n].std()
    R = R / unit
    A = base(X.to_numpy(), True)
    A = A / A[:n].std(0)
    every = np.arange(1, len(R))
    linear = np.zeros((len(R), len(HORIZONS)))
    for j, h in enumerate(HORIZONS):
        linear[every, j] = tuned(R, A, n, every, h)
    direct, fixes = (np.zeros((len(R), len(HORIZONS))) for _ in range(2))
    for j, h in enumerate(HORIZONS):
        direct[:-h, j] = R[h:]
        fixes[:-h, j] = R[h:] - linear[:-h, j]
    use = np.arange(goal[0] - max(HORIZONS), goal[-1])
    both = np.column_stack([R, A])
    nets = {
        "LSTM": np.mean([lstm(R[:, None], direct, n, use, s) for s in range(a.seeds)], 0),
        "LSTM+hepsi": np.mean([lstm(both, direct, n, use, s) for s in range(a.seeds)], 0),
        "dogrusal+LSTM": linear[use] + np.mean([lstm(both, fixes, n, use, s) for s in range(a.seeds)], 0),
    }
    for j, h in enumerate(HORIZONS):
        P = {"takvim+trend": np.zeros(len(goal)), "AR2": ridge(R, None, np.arange(1, n - h), goal - h, h, 0)}
        P["AR2+hepsi"] = linear[goal - h, j]
        P |= {k: v[goal - h - use[0], j] for k, v in nets.items()}
        for k, p in P.items():
            errors.setdefault((h, k), {})[start] = unit * (R[goal] - p)
rows = []
for (h, k), e in errors.items():
    full, ref = np.concatenate(list(e.values())), np.concatenate(list(errors[h, "AR2"].values()))
    gain = block_bootstrap(ref**2, full**2) if k != "AR2" else (0, 0, 0)
    rows.append((h, k, np.sqrt((full**2).mean()), *gain, *(np.sqrt((v**2).mean()) for v in e.values())))
cols = ["ufuk_ay", "model", "rmse_cm", "azalma_AR2", "alt95", "ust95"] + [f"rmse_{s}_{s + 3}" for s in a.starts]
tab = pd.DataFrame(rows, columns=cols).round(2)
tab.to_csv(f"{a.out}/basin_forecast.csv", index=False)
print(tab.to_string(index=False))
