"""Testler gerçek veriye ihtiyaç duymaz: trendi bilinen küçük bir yapay altimetri dosyası üretilir."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

TREND_MM_YIL = 3.0


@pytest.fixture(scope="session")
def nc_path(tmp_path_factory):
    rng = np.random.default_rng(0)
    time = pd.date_range("1993-01-01", "2026-04-01", freq="MS")
    lat = np.arange(40.625, 47, 0.25)
    lon = np.arange(27.375, 42, 0.25)
    years = (time.year + (time.month - 1) / 12).to_numpy()
    season = 0.05 * np.sin(2 * np.pi * (time.month.to_numpy() - 1) / 12)
    signal = TREND_MM_YIL * 1e-3 * (years - 2010) + season
    sla = signal[:, None, None] + rng.normal(0, 0.01, (len(time), len(lat), len(lon)))
    sla[:, :2, :2] = np.nan  # kara
    path = tmp_path_factory.mktemp("veri") / "yapay.nc"
    ds = xr.Dataset(
        {"sla": (("time", "latitude", "longitude"), sla)},
        coords={"time": time, "latitude": lat, "longitude": lon},
    )
    ds.to_netcdf(path)
    return path


@pytest.fixture(scope="session")
def sst_dir(tmp_path_factory):
    """Gerçek dosyalarla aynı düzende iki Excel: her yıl bir sayfa, son satır ortalama, 0,6 °C/10 yıl ısınma."""
    folder = tmp_path_factory.mktemp("sst")
    lat, lon = (x.ravel() for x in np.meshgrid(np.arange(40.625, 47, 0.25), np.arange(27.375, 42, 0.25), indexing="ij"))
    names = pd.date_range("2000-01-01", periods=12, freq="MS").strftime("%b")
    rng = np.random.default_rng(2)
    for first, last in ((1993, 2009), (2010, 2026)):
        with pd.ExcelWriter(folder / f"SST_Detayli_{first}_{last}.xlsx") as book:
            for year in range(first, last + 1):
                m = np.arange(12 if year < 2026 else 10)
                base = 15 + 0.06 * (year + m / 12 - 2010) + 8 * np.sin(2 * np.pi * m / 12)
                v = base + rng.normal(0, 0.2, (len(lat), len(m)))
                v[0] = np.nan  # kara
                df = pd.DataFrame(v, columns=names[: len(m)]).astype(object).where(np.isfinite(v), "NaN")
                df.insert(0, "lat", lat)
                df.insert(1, "lon", lon)
                df.loc[len(df)] = ["", "Ortalama (°C)", *np.nanmean(v, axis=0)]
                df.to_excel(book, sheet_name=str(year), index=False)
    return folder
