"""
Rüzgâr, basınç ve yağış deniz seviyesi tahminini ne kadar iyileştirir? İki soru ayrı ayrı ölçülür:
  "geçmiş hava"    : yalnızca başlangıç ayının ve bir önceki ayın havası; gerçek tahminde kullanılabilir.
  "bilinen gelecek": hedef aya kadarki GERÇEK hava da verilir; gerçek bir tahmin değildir, hava verisinden
                     (kusursuz hava tahmini olsaydı) beklenebilecek kazancın üst sınırını ölçer.
Referans, hücre bazlı AR(2)'dir. Test ayları, hücreler ve bootstrap 10_evidence.py ile aynıdır.
Çıktılar: weather_test.csv, weather_test_folds.csv, weather_test.png
Önce:        python scripts/11_fetch_era5.py
Çalıştırma:  python scripts/12_weather_test.py
"""

import argparse
import os

import matplotlib
import numpy as np
import pandas as pd
import xarray as xr

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from karadeniz.data import fully_valid, load_sla, time_axes
from karadeniz.forecast import HORIZONS, ar_predict, block_bootstrap, fit_base

ap = argparse.ArgumentParser()
ap.add_argument("--nc", default="data/yeni_altimetri_verisi.nc")
ap.add_argument("--era5", default="data", help="era5_wind_msl.nc ve era5_precip.nc dosyalarının klasörü")
ap.add_argument("--out", default="results")
ap.add_argument("--val-months", type=int, default=36)
ap.add_argument("--boot", type=int, default=5000)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

PENALTIES = (0.0001, 0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0)
STRAITS = dict(lat=(36, 41), lon=(23, 30))  # Ege, Çanakkale, Marmara
DANUBE = dict(lat=(43, 50), lon=(9, 29))  # Tuna havzasının kabaca kutusu
GROUPS = {
    "rüzgâr": ("wind",),
    "basınç": ("msl",),
    "yağış": ("rain",),
    "rüzgâr + basınç + yağış": ("wind", "msl", "rain"),
}
ALL = "rüzgâr + basınç + yağış"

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


# ---------------- hava serileri ----------------
def box_mean(x, lat_name, lon_name, box):
    """cos(enlem) ağırlıklı kutu ortalaması."""
    la, lo = x[lat_name], x[lon_name]
    x = x.where(
        (la >= box["lat"][0]) & (la <= box["lat"][1]) & (lo >= box["lon"][0]) & (lo <= box["lon"][1]), drop=True
    )
    return x.weighted(np.cos(np.deg2rad(x[lat_name]))).mean((lat_name, lon_name)).to_numpy()


era = xr.open_dataset(f"{a.era5}/era5_wind_msl.nc").sel(time=idx).load()
at_cells = dict(
    latitude=xr.DataArray(lat, dims="cell"),
    longitude=xr.DataArray(lon, dims="cell"),
)
area = np.cos(np.deg2rad(lat))
local, basin, straits = {}, {}, {}
for k in ("tx", "ty", "msl"):
    local[k] = era[k].interp(**at_cells).to_numpy()
    basin[k] = np.average(local[k], axis=1, weights=area)
    straits[k] = box_mean(era[k], "latitude", "longitude", STRAITS)

rain = xr.open_dataset(f"{a.era5}/era5_precip.nc").load()
SEA = dict(lat=(41, 47), lon=(27.5, 42))
tp = {}
for name, box in (("deniz", SEA), ("Tuna", DANUBE)):
    old = pd.Series(box_mean(rain.tp_wb2, "lat15", "lon15", box), rain.time_wb2.to_index())
    new = pd.Series(box_mean(rain.tp_aws, "latitude", "longitude", box), rain.time_aws.to_index())
    both = old.index.intersection(new.index)
    print(
        f"yağış, {name}: iki kaynağın {len(both)} ortak ayında oran {new[both].mean() / old[both].mean():.3f}, "
        f"korelasyon {np.corrcoef(old[both], new[both])[0, 1]:.4f}"
    )
    tp[name] = pd.concat([old, new[new.index > old.index[-1]]]).reindex(idx).to_numpy()
    assert np.isfinite(tp[name]).all()


def weather(group):
    """(T, N veya 1, değişken) hava değişkenleri."""
    if group == "rain":
        return np.stack([tp["deniz"], tp["Tuna"]], -1)[:, None]
    keys = ("tx", "ty") if group == "wind" else ("msl",)
    shared = np.stack([s[k] for k in keys for s in (basin, straits)], -1)[:, None]
    return np.concatenate(
        [np.stack([local[k] for k in keys], -1), np.broadcast_to(shared, (T, N, shared.shape[-1]))], -1
    )


RAW = {g: weather(g) for g in ("wind", "msl", "rain")}


def anomalies(train_n):
    """Mevsimi yalnızca eğitim aylarından çıkarılmış, eğitim dönemi sapmasına bölünmüş hava değişkenleri."""
    out = {}
    for g, x in RAW.items():
        flat = x.reshape(T, -1)
        r = flat - fit_base(flat, tyear, months, train_n, trend=False)
        out[g] = (r / r[:train_n].std(0)).reshape(x.shape)
    return out


# ---------------- model: AR(2) terimleri cezasız, hava terimleri ridge cezalı ----------------
def features(W, groups, o, h, mode, cells):
    """mode: "geçmiş" başlangıç ayı ve bir önceki ay; "hedef" yalnız hedef ay; "hepsi" geçmiş + hedef aya kadar her ay
    (hedef ay, ondan önceki ay ve daha önceki ara ayların ortalaması)."""
    pick = []
    if mode != "hedef":
        pick += [[0], [-1]]
    if mode != "geçmiş":
        pick.append([h])
    if mode == "hepsi" and h > 1:
        pick.append([h - 1])
    if mode == "hepsi" and h > 2:
        pick.append(range(1, h - 1))
    cols = []
    for g in groups:
        w = W[g] if W[g].shape[1] == 1 else W[g][:, cells]
        cols += [np.mean([w[o + k] for k in ks], axis=0) for ks in pick]
    n = np.arange(N)[cells].size
    return np.concatenate([np.broadcast_to(c, (len(o), n, c.shape[-1])) for c in cols], -1)


def solve_predict(R, X, t, o, Xo, h, penalties):
    """t aylarında eğitilir, o aylarından tahmin eder; her ceza için bir tahmin döner."""
    A = np.concatenate([R[t][..., None], R[t - 1][..., None], X], -1).transpose(1, 0, 2)
    B = np.concatenate([R[o][..., None], R[o - 1][..., None], Xo], -1).transpose(1, 0, 2)
    G = A.transpose(0, 2, 1) @ A
    b = A.transpose(0, 2, 1) @ R[t + h].T[..., None]
    D = np.diag([0.0, 0.0] + [1.0] * X.shape[-1]) * len(t)
    return [(B @ np.linalg.solve(G + lam * D, b))[..., 0].T for lam in penalties]


def weather_predict(R, W, groups, og, train_n, h, mode):
    """Ceza, eğitim döneminin son `val_months` başlangıç ayında ve her beşinci hücrede seçilir; test ayları girmez."""

    def fit(cells, t, o, penalties):
        X, Xo = (features(W, groups, q, h, mode, cells) for q in (t, o))
        return solve_predict(R[:, cells], X, t, o, Xo, h, penalties)

    va = np.arange(train_n - h - a.val_months, train_n - h)
    some = slice(None, None, 5)
    trial = fit(some, np.arange(1, va[0] + 1 - h), va, PENALTIES)
    lam = PENALTIES[int(np.argmin([np.mean((R[va + h][:, some] - p) ** 2) for p in trial]))]
    return fit(slice(None), np.arange(1, train_n - h), og, [lam])[0], lam


def setup(end):
    n0 = n_until(end)
    return n0, Y - fit_base(Y, tyear, months, n0), anomalies(n0)


# ---------------- ana test: 2016-01 sonrası ----------------
train_n, R, W = setup("2015-12")
tg = np.arange(train_n, T)
rows, monthly = [], {}
for h in HORIZONS:
    og = tg - h
    ref = ((R[tg] - ar_predict(R, og, train_n, h)) ** 2).mean(1)
    rows.append((h, "AR(2)", "hava yok", np.sqrt(ref.mean()), 0.0, np.nan, np.nan, np.nan, ""))
    runs = [("geçmiş hava", g, "geçmiş") for g in GROUPS]
    runs.append(("bilinen gelecek, yalnız hedef ay", ALL, "hedef"))
    runs.append(("bilinen gelecek, hedef aya kadar her ay", ALL, "hepsi"))
    for kind, g, mode in runs:
        p, lam = weather_predict(R, W, GROUPS[g], og, train_n, h, mode)
        e = ((R[tg] - p) ** 2).mean(1)
        gain, lo, hi = block_bootstrap(ref, e, n=a.boot)
        verdict = "işe yarıyor" if lo > 0 else "kötüleştiriyor" if hi < 0 else "fark kanıtlanamadı"
        rows.append((h, g, kind, np.sqrt(e.mean()), gain, lo, hi, lam, verdict))
    # sahte hava: aynı takvim ayı korunarak 5 yıl kaydırılmış seri; kazanç vermemeli
    shifted = {k: np.roll(w, 60, axis=0) for k, w in W.items()}
    p, lam = weather_predict(R, shifted, GROUPS[ALL], og, train_n, h, "hepsi")
    e = ((R[tg] - p) ** 2).mean(1)
    rows.append(
        (h, ALL, "denetim: 5 yıl kaydırılmış hava", np.sqrt(e.mean()), *block_bootstrap(ref, e, n=a.boot), lam, "")
    )
cols = ["ufuk_ay", "hava", "bilgi", "rmse_cm", "rmse_azalmasi_yuzde", "alt95", "ust95", "ceza", "sonuc"]
tab = pd.DataFrame(rows, columns=cols).round(2)
tab.to_csv(f"{a.out}/weather_test.csv", index=False)
print("\n" + tab.to_string(index=False))

# ---------------- sonuç seçilen test dönemine mi bağlı? ----------------
rows = []
for end, last in (("2005-12", "2010-12"), ("2010-12", "2015-12"), ("2015-12", "2020-12"), ("2020-12", "2026-04")):
    n0, r, w = setup(end)
    t = np.arange(n0, n_until(last))
    for h in HORIZONS:
        ref = np.sqrt(np.mean((r[t] - ar_predict(r, t - h, n0, h)) ** 2))
        past, known = (
            np.sqrt(np.mean((r[t] - weather_predict(r, w, GROUPS[ALL], t - h, n0, h, mode)[0]) ** 2))
            for mode in ("geçmiş", "hepsi")
        )
        gains = [100 * (1 - v / ref) for v in (past, known)]
        rows.append((f"{idx[t[0]]:%Y-%m}..{idx[t[-1]]:%Y-%m}", h, ref, past, known, *gains))
folds = pd.DataFrame(
    rows,
    columns=[
        "test_donemi",
        "ufuk_ay",
        "AR(2)",
        "AR(2) + geçmiş hava",
        "AR(2) + bilinen gelecek hava",
        "gecmis_kazanc_yuzde",
        "tavan_kazanc_yuzde",
    ],
).round(2)
folds.to_csv(f"{a.out}/weather_test_folds.csv", index=False)
print("\nFarklı test dönemleri, RMSE (cm):\n" + folds.to_string(index=False))

# ---------------- şekil ----------------
plt.rcParams.update({"font.size": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False})
plt.rcParams.update({"axes.spines.right": False, "axes.titlesize": 9, "axes.titlelocation": "left"})
KNOWN, PAST = "#6B6B6B", "#0072B2"
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.3})


def interval(axis, d, pos, horizontal, **kw):
    err = [d.rmse_azalmasi_yuzde - d.alt95, d.ust95 - d.rmse_azalmasi_yuzde]
    xy = (d.rmse_azalmasi_yuzde, pos) if horizontal else (pos, d.rmse_azalmasi_yuzde)
    axis.errorbar(*xy, **{"xerr" if horizontal else "yerr": err}, ls="none", capsize=2.5, lw=1.3, ms=5, **kw)


one = tab[tab.ufuk_ay == 1]
past = one[one.bilgi == "geçmiş hava"].set_index("hava").loc[[ALL, "basınç", "rüzgâr", "yağış"]]
interval(ax, past, np.arange(4)[::-1] + 1, True, fmt="s", color=PAST)
interval(ax, one[one.bilgi == "bilinen gelecek, yalnız hedef ay"], [0], True, fmt="o", color=KNOWN, mfc="white")
ax.set_yticks(
    [4, 3, 2, 1, 0], ["Üçü birden", "Yalnız basınç", "Yalnız rüzgâr", "Yalnız yağış", "Hedef ayın havası,\nüçü birden"]
)
ax.set_ylim(-0.6, 4.6)
ax.set_xlabel("RMSE'deki azalma (%), AR(2)'ye göre")
ax.set_title("1 ay sonrası: kazancı geçmiş havanın\nhangi parçası sağlıyor?")
pos = np.arange(len(HORIZONS))
for kind, dx, kw in (
    (
        "bilinen gelecek, hedef aya kadar her ay",
        0.1,
        dict(fmt="o", color=KNOWN, mfc="white", label="Gelecek hava biliniyor (üst sınır)"),
    ),
    ("geçmiş hava", -0.1, dict(fmt="s", color=PAST, label="Yalnız geçmiş hava (gerçek tahmin)")),
):
    interval(bx, tab[(tab.bilgi == kind) & (tab.hava == ALL)], pos + dx, False, **kw)
bx.set_xticks(pos, [f"{h} ay" for h in HORIZONS])
bx.set_xlabel("Kaç ay sonrası")
bx.set_ylabel("RMSE'deki azalma (%)")
bx.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(-0.02, 1.0), borderaxespad=0, handletextpad=0.4)
ax.axvline(0, color="#999999", lw=0.8, zorder=0)
bx.axhline(0, color="#999999", lw=0.8, zorder=0)
fig.savefig(f"{a.out}/weather_test.png", dpi=300, bbox_inches="tight")
