"""
ERA5'ten Karadeniz ve çevresinin aylık rüzgâr, deniz seviyesi basıncı ve yağış ortalamalarını indirir.
Kayıt gerektirmeyen açık kopyalar kullanılır:
  rüzgâr, basınç     : AWS nsf-ncar-era5, saatlik, 0,25 derece
  yağış, 2022'ye dek : Google weatherbench2, 6 saatlik, 1,5 derece
  yağış, 2022 sonrası: AWS nsf-ncar-era5, saatlik, 0,25 derece (2022 iki kaynakta da alınır, uyum denetlenir)
Çıktı: data/era5_wind_msl.nc ve data/era5_precip.nc
Çalıştırma:  python scripts/11_fetch_era5.py    (yaklaşık 75 GB okunur, çıktılar birkaç on MB; yarıda kalırsa kaldığı yerden sürer)
"""

import argparse
import calendar
import itertools
import os
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import fsspec
import h5py
import numpy as np
import pandas as pd
import xarray as xr

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data")
ap.add_argument("--start", default="1993-01")
ap.add_argument("--end", default="2026-04")
ap.add_argument("--workers", type=int, default=8, help="işlem başına yaklaşık 0,6 GB bellek")
ap.add_argument("--only", choices=["wind", "precip"], help="yalnızca bu bölümü indir")
a = ap.parse_args()

AWS = "https://nsf-ncar-era5.s3.amazonaws.com/"
WB2 = (
    "https://storage.googleapis.com/weatherbench2/datasets/era5/"
    "1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
)
OVERLAP = "2022-01"  # yağışın iki kaynağının birlikte alındığı ilk ay
# ERA5 ızgarasında 55-35 K, 5-45 D: Karadeniz, Marmara, Ege ve Tuna havzası
ROWS, COLS = slice(140, 221), slice(20, 181)
LAT, LON = 90 - 0.25 * np.arange(721)[ROWS], 0.25 * np.arange(1440)[COLS]


def decode(raw, info, dset):
    if info.filter_mask:
        raise ValueError("beklenmeyen HDF5 filtresi")
    if dset.compression == "gzip":
        raw = zlib.decompress(raw)
    if dset.shuffle:
        raw = np.frombuffer(raw, np.uint8).reshape(dset.dtype.itemsize, -1).T.tobytes()
    return np.frombuffer(raw, dset.dtype).reshape(dset.chunks)


def read(path, name):
    """Yalnızca bölgeyi içeren parçaları, hepsini aynı anda isteyerek okur."""
    for attempt in range(5):
        try:
            fs = fsspec.filesystem("https")
            url = AWS + path
            with fs.open(url, block_size=2**18, cache_type="blockcache") as fh, h5py.File(fh, "r") as f:
                d = f[name]
                assert set(d._filters) <= {"gzip", "shuffle"}, d._filters
                sel = [range(0, n, c) for n, c in zip(d.shape[:-2], d.chunks[:-2])]
                for s, c in ((ROWS, d.chunks[-2]), (COLS, d.chunks[-1])):
                    sel.append(range(s.start // c * c, s.stop, c))
                info = [d.id.get_chunk_info_by_coord(o) for o in itertools.product(*sel)]
                lo = [i.byte_offset for i in info]
                raw = fs.cat_ranges([url] * len(info), lo, [i.byte_offset + i.size for i in info], on_error="raise")
                out = np.empty((*d.shape[:-2], ROWS.stop - ROWS.start, COLS.stop - COLS.start), np.float32)
                origin = [0] * (d.ndim - 2) + [ROWS.start, COLS.start]
                for r, i in zip(raw, info):
                    x, dst, src = decode(r, i, d), [], []
                    for o, n, c, z in zip(i.chunk_offset, out.shape, d.chunks, origin):
                        a0, a1 = max(o - z, 0), min(o - z + c, n)
                        dst.append(slice(a0, a1))
                        src.append(slice(a0 + z - o, a1 + z - o))
                    out[tuple(dst)] = x[tuple(src)]
                return out
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def surface(month, code, name):
    y, m = month.year, month.month
    span = f"{y}{m:02d}0100_{y}{m:02d}{calendar.monthrange(y, m)[1]}23"
    x = read(f"e5.oper.an.sfc/{y}{m:02d}/e5.oper.an.sfc.{code}.ll025sc.{span}.nc", name)
    assert len(x) == 24 * calendar.monthrange(y, m)[1] and np.isfinite(x).all(), (month, name)
    return x


def wind_month(month):
    """Aylık ortalama rüzgâr, |U|u ve |U|v (rüzgâr gerilmesiyle orantılı) ve basınç. Biten ay diske yazılır."""
    cache = f"{a.out}/era5_aylar/{month:%Y%m}.npy"
    if os.path.exists(cache):
        return np.load(cache)
    u, v = surface(month, "128_165_10u", "VAR_10U"), surface(month, "128_166_10v", "VAR_10V")
    speed = np.hypot(u, v)
    means = [x.mean(0, dtype=np.float64) for x in (u, v, speed * u, speed * v)]
    del u, v, speed
    means.append(surface(month, "128_151_msl", "MSL").mean(0, dtype=np.float64))
    np.save(cache, means)
    return means


def precip_half(job):
    """Yarım aylık dosya: her değer bir önceki saatin ortalama yağış hızı. Saat toplamlarını aylara dağıtır."""
    first, second = job
    begin = first + pd.Timedelta(days=15 if second else 0, hours=6)
    end = (first + pd.DateOffset(months=1) if second else first + pd.Timedelta(days=15)) + pd.Timedelta(hours=6)
    x = read(
        f"e5.oper.fc.sfc.meanflux/{first:%Y%m}/e5.oper.fc.sfc.meanflux.235_055_mtpr.ll025sc."
        f"{begin:%Y%m%d%H}_{end:%Y%m%d%H}.nc",
        "MTPR",
    )
    x = x.reshape(-1, *x.shape[2:])
    hours = pd.date_range(begin, periods=len(x), freq="h")
    assert hours[-1] + pd.Timedelta(hours=1) == end and np.isfinite(x).all(), job
    label = hours.to_period("M")
    return [(p, x[label == p].sum(0, dtype=np.float64), int((label == p).sum())) for p in label.unique()]


def precip_aws(pool, months):
    jobs = [(m, s) for m in [months[0] - pd.DateOffset(months=1), *months] for s in (False, True)][1:]
    total, count = {}, {}
    for part in pool.map(precip_half, jobs):
        for p, s, n in part:
            total[p], count[p] = total.get(p, 0) + s, count.get(p, 0) + n
    out = []
    for m in months:
        p = m.to_period("M")
        assert count[p] == 24 * p.days_in_month, p
        out.append(total[p] / count[p] * 86400)
    return np.stack(out)


def precip_wb2(months):
    ds = xr.open_zarr(WB2, chunks={})[["total_precipitation_6hr"]]
    ds = ds.sel(time=slice(months[0], months[-1] + pd.DateOffset(months=1)))
    lat = ds.latitude.values
    ds = ds.isel(latitude=np.flatnonzero((lat >= 35) & (lat <= 55)), longitude=slice(4, 31)).load(
        scheduler="threads", num_workers=a.workers
    )
    # değer, etiketten önceki 6 saatin toplamı (m)
    ds = ds.assign_coords(time=ds.time - np.timedelta64(6, "h"))
    x = ds.total_precipitation_6hr.resample(time="MS").sum() * 1000
    x = x.sel(time=months)
    x = x / xr.DataArray(months.days_in_month, coords={"time": months})
    return x.transpose("time", "latitude", "longitude").sortby("latitude")


def main():
    months = pd.date_range(a.start, a.end, freq="MS")
    enc = {"zlib": True, "dtype": "float32"}
    with ProcessPoolExecutor(a.workers) as pool:
        if a.only != "wind":
            late = months[months >= OVERLAP]
            early = months[months <= "2022-12-01"]
            parts = {}
            if len(early):
                parts["tp_wb2"] = precip_wb2(early).rename(latitude="lat15", longitude="lon15", time="time_wb2")
            if len(late):
                parts["tp_aws"] = (("time_aws", "latitude", "longitude"), precip_aws(pool, late))
            ds = xr.Dataset(parts, coords={"time_aws": late, "latitude": LAT, "longitude": LON})
            ds.attrs["units"] = "mm/gün"
            ds.to_netcdf(f"{a.out}/era5_precip.nc", encoding={k: enc for k in parts})
            print("yağış tamam", flush=True)
        if a.only != "precip":
            os.makedirs(f"{a.out}/era5_aylar", exist_ok=True)
            rows = []
            for i, r in enumerate(pool.map(wind_month, months)):
                rows.append(r)
                if i % 40 == 39:
                    print(f"rüzgâr ve basınç: {i + 1}/{len(months)} ay", flush=True)
            names = ["u10", "v10", "tx", "ty", "msl"]
            ds = xr.Dataset(
                {k: (("time", "latitude", "longitude"), np.stack([r[j] for r in rows])) for j, k in enumerate(names)},
                coords={"time": months, "latitude": LAT, "longitude": LON},
            )
            ds.to_netcdf(f"{a.out}/era5_wind_msl.nc", encoding={k: enc for k in names})
    print("bitti")


if __name__ == "__main__":
    main()
