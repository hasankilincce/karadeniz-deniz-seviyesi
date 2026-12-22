"""ERA5 hava değişkenleri ve AR(2)'ye hava terimleri ekleyen ridge modeli."""

import numpy as np
import pandas as pd
import xarray as xr

from karadeniz.forecast import fit_base

PENALTIES = (0.0001, 0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0)
STRAITS = dict(lat=(36, 41), lon=(23, 30))  # Ege, Çanakkale, Marmara
DANUBE = dict(lat=(43, 50), lon=(9, 29))  # Tuna havzasının kabaca kutusu
SEA = dict(lat=(41, 47), lon=(27.5, 42))
GROUPS = {
    "rüzgâr": ("wind",),
    "basınç": ("msl",),
    "yağış": ("rain",),
    "rüzgâr + basınç + yağış": ("wind", "msl", "rain"),
}
ALL = "rüzgâr + basınç + yağış"


def box_mean(x, lat_name, lon_name, box):
    """cos(enlem) ağırlıklı kutu ortalaması."""
    la, lo = x[lat_name], x[lon_name]
    x = x.where(
        (la >= box["lat"][0]) & (la <= box["lat"][1]) & (lo >= box["lon"][0]) & (lo <= box["lon"][1]), drop=True
    )
    return x.weighted(np.cos(np.deg2rad(x[lat_name]))).mean((lat_name, lon_name)).to_numpy()


def load_rain(folder, idx):
    """Karadeniz ve Tuna kutusunun yağışı, (T, 2). İki kaynak ortak dönemin sonunda uç uca eklenir."""
    rain = xr.open_dataset(f"{folder}/era5_precip.nc").load()
    out = []
    for name, box in (("deniz", SEA), ("Tuna", DANUBE)):
        old = pd.Series(box_mean(rain.tp_wb2, "lat15", "lon15", box), rain.time_wb2.to_index())
        new = pd.Series(box_mean(rain.tp_aws, "latitude", "longitude", box), rain.time_aws.to_index())
        both = old.index.intersection(new.index)
        print(
            f"yağış, {name}: iki kaynağın {len(both)} ortak ayında oran {new[both].mean() / old[both].mean():.3f}, "
            f"korelasyon {np.corrcoef(old[both], new[both])[0, 1]:.4f}"
        )
        out.append(pd.concat([old, new[new.index > old.index[-1]]]).reindex(idx).to_numpy())
    out = np.stack(out, -1)
    assert np.isfinite(out).all()
    return out


class Weather:
    """Her grup için (T, N, değişken) dizi; bütün hücrelerde aynı olan yağışta N = 1.

    Rüzgâr ve basınçta önce hücrenin kendi değeri, sonra Karadeniz ve Ege-Marmara ortalamaları gelir.
    """

    def __init__(self, folder, idx, tyear, months, lat, lon):
        self.tyear, self.months = tyear, months
        era = xr.open_dataset(f"{folder}/era5_wind_msl.nc").sel(time=idx).load()
        at = dict(latitude=xr.DataArray(lat, dims="cell"), longitude=xr.DataArray(lon, dims="cell"))
        area = np.cos(np.deg2rad(lat))
        self.raw = {"rain": load_rain(folder, idx)[:, None]}
        for group, keys in (("wind", ("tx", "ty")), ("msl", ("msl",))):
            local = np.stack([era[k].interp(**at).to_numpy() for k in keys], -1)
            shared = []
            for i, k in enumerate(keys):
                shared += [np.average(local[..., i], axis=1, weights=area)]
                shared += [box_mean(era[k], "latitude", "longitude", STRAITS)]
            shared = np.broadcast_to(np.stack(shared, -1)[:, None], (*local.shape[:2], len(shared)))
            self.raw[group] = np.concatenate([local, shared], -1)

    def anomalies(self, train_n):
        """Mevsimi yalnızca eğitim aylarından çıkarılmış, eğitim dönemi sapmasına bölünmüş değişkenler."""
        out = {}
        for g, x in self.raw.items():
            flat = x.reshape(len(x), -1)
            r = flat - fit_base(flat, self.tyear, self.months, train_n, trend=False)
            out[g] = (r / r[:train_n].std(0)).reshape(x.shape)
        return out


def features(W, groups, o, h, mode, cells, n):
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
    return np.concatenate([np.broadcast_to(c, (len(o), n, c.shape[-1])) for c in cols], -1)


def solve_predict(R, X, t, o, Xo, h, penalties):
    """t aylarında eğitilir, o aylarından tahmin eder; her ceza için bir tahmin döner. AR(2) terimleri cezasızdır."""
    A = np.concatenate([R[t][..., None], R[t - 1][..., None], X], -1).transpose(1, 0, 2)
    B = np.concatenate([R[o][..., None], R[o - 1][..., None], Xo], -1).transpose(1, 0, 2)
    G = A.transpose(0, 2, 1) @ A
    b = A.transpose(0, 2, 1) @ R[t + h].T[..., None]
    D = np.diag([0.0, 0.0] + [1.0] * X.shape[-1]) * len(t)
    return [(B @ np.linalg.solve(G + lam * D, b))[..., 0].T for lam in penalties]


def weather_predict(R, W, groups, og, train_n, h, mode, val_months=36):
    """Ceza, eğitim döneminin son `val_months` başlangıç ayında ve her beşinci hücrede seçilir; test ayları girmez."""

    def fit(cells, t, o, penalties):
        r = R[:, cells]
        X, Xo = (features(W, groups, q, h, mode, cells, r.shape[1]) for q in (t, o))
        return solve_predict(r, X, t, o, Xo, h, penalties)

    va = np.arange(train_n - h - val_months, train_n - h)
    some = slice(None, None, 5)
    trial = fit(some, np.arange(1, va[0] + 1 - h), va, PENALTIES)
    lam = PENALTIES[int(np.argmin([np.mean((R[va + h][:, some] - p) ** 2) for p in trial]))]
    return fit(slice(None), np.arange(1, train_n - h), og, [lam])[0], lam
