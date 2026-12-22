"""
Rüzgâr, basınç ve yağış deniz seviyesi tahminini ne kadar iyileştirir? İki soru ayrı ayrı ölçülür:
  "geçmiş hava"    : yalnızca başlangıç ayının ve bir önceki ayın havası; gerçek tahminde kullanılabilir.
  "bilinen gelecek": hedef aya kadarki GERÇEK hava da verilir; gerçek bir tahmin değildir, hava verisinden
                     (kusursuz hava tahmini olsaydı) beklenebilecek kazancın üst sınırını ölçer.
Referans, hücre bazlı AR(2)'dir. Test ayları, hücreler ve bootstrap 10_evidence.py ile aynıdır.
09_convlstm_ablation.py hava varyantlarıyla çalıştırılmışsa ConvLSTM de aynı aylarda karşılaştırılır.
Çıktılar: weather_test.csv, weather_test_folds.csv, weather_test.png, weather_convlstm.csv
Önce:        python scripts/11_fetch_era5.py
Çalıştırma:  python scripts/12_weather_test.py
"""

import argparse
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from karadeniz.data import fully_valid, load_sla, time_axes
from karadeniz.forecast import HORIZONS, ar_predict, block_bootstrap, fit_base
from karadeniz.weather import ALL, GROUPS, Weather, weather_predict

ap = argparse.ArgumentParser()
ap.add_argument("--nc", default="data/yeni_altimetri_verisi.nc")
ap.add_argument("--era5", default="data", help="era5_wind_msl.nc ve era5_precip.nc dosyalarının klasörü")
ap.add_argument("--out", default="results")
ap.add_argument("--val-months", type=int, default=36)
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


weather = Weather(a.era5, idx, tyear, months, lat, lon)


def setup(end):
    n0 = n_until(end)
    return n0, Y - fit_base(Y, tyear, months, n0), weather.anomalies(n0)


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
        p, lam = weather_predict(R, W, GROUPS[g], og, train_n, h, mode, a.val_months)
        e = ((R[tg] - p) ** 2).mean(1)
        gain, lo, hi = block_bootstrap(ref, e, n=a.boot)
        verdict = "işe yarıyor" if lo > 0 else "kötüleştiriyor" if hi < 0 else "fark kanıtlanamadı"
        rows.append((h, g, kind, np.sqrt(e.mean()), gain, lo, hi, lam, verdict))
        if (kind, g) == ("geçmiş hava", ALL):
            monthly["AR(2)", h], monthly["AR(2) + hava", h] = ref, e
    # sahte hava: aynı takvim ayı korunarak 5 yıl kaydırılmış seri; kazanç vermemeli
    shifted = {k: np.roll(w, 60, axis=0) for k, w in W.items()}
    p, lam = weather_predict(R, shifted, GROUPS[ALL], og, train_n, h, "hepsi", a.val_months)
    e = ((R[tg] - p) ** 2).mean(1)
    rows.append(
        (h, ALL, "denetim: 5 yıl kaydırılmış hava", np.sqrt(e.mean()), *block_bootstrap(ref, e, n=a.boot), lam, "")
    )
cols = ["ufuk_ay", "hava", "bilgi", "rmse_cm", "rmse_azalmasi_yuzde", "alt95", "ust95", "ceza", "sonuc"]
tab = pd.DataFrame(rows, columns=cols).round(2)
tab.to_csv(f"{a.out}/weather_test.csv", index=False)
print("\n" + tab.to_string(index=False))

# ---------------- hava verili ConvLSTM ----------------
NETS = {"temel": "ConvLSTM", "hava": "ConvLSTM + hava", "hava_uzerine": "AR(2) + hava + ConvLSTM düzeltmesi"}
paths = [f"{a.out}/ablation_convlstm_monthly.csv", f"{a.out}/weather_convlstm_monthly.csv"]
if all(map(os.path.exists, paths)):
    net = pd.concat([pd.read_csv(p, dtype={"tohum": str}) for p in paths])
    for (m, s, h), g in net[net.model.isin(NETS)].groupby(["model", "tohum", "ufuk_ay"]):
        g = g.sort_values("ay")
        assert list(g.ay) == [f"{d:%Y-%m}" for d in idx[tg]], "ConvLSTM sonuçları başka test aylarına ait"
        monthly[NETS[m] + ("" if s == "ortalama" else f" [tohum {s}]"), h] = g.mse_cm2.to_numpy()
    rows = []
    for (m, h), e in monthly.items():
        row = [h, m, np.sqrt(e.mean())]
        for against in ("AR(2)", "ConvLSTM", "AR(2) + hava"):
            row += block_bootstrap(monthly[against, h], e, n=a.boot) if m != against else (0.0, np.nan, np.nan)
        rows.append(row)
    cols = [f"{x} ({r})" for r in ("AR(2)", "ConvLSTM", "AR(2) + hava") for x in ("azalma_yuzde", "alt95", "ust95")]
    cmp = pd.DataFrame(rows, columns=["ufuk_ay", "model", "rmse_cm", *cols]).round(2)
    cmp = cmp.sort_values(["ufuk_ay", "model"])
    cmp.to_csv(f"{a.out}/weather_convlstm.csv", index=False)
    print("\nHava verili ConvLSTM; azalma sütunları parantezdeki modele göre:\n" + cmp.to_string(index=False))

# ---------------- sonuç seçilen test dönemine mi bağlı? ----------------
rows = []
for end, last in (("2005-12", "2010-12"), ("2010-12", "2015-12"), ("2015-12", "2020-12"), ("2020-12", "2026-04")):
    n0, r, w = setup(end)
    t = np.arange(n0, n_until(last))
    for h in HORIZONS:
        ref = np.sqrt(np.mean((r[t] - ar_predict(r, t - h, n0, h)) ** 2))
        past, known = (
            np.sqrt(np.mean((r[t] - weather_predict(r, w, GROUPS[ALL], t - h, n0, h, mode, a.val_months)[0]) ** 2))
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
