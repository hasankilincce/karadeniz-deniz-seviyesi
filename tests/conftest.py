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
def era5_dir(tmp_path_factory):
    """Yapay aylık hava alanları: gerçek ERA5 dosyalarıyla aynı adlar ve ızgaralar, rastgele değerler."""
    rng = np.random.default_rng(1)
    time = pd.date_range("1993-01-01", "2026-04-01", freq="MS")
    lat, lon = np.arange(55, 34.9, -1.0), np.arange(5, 45.1, 1.0)
    out = tmp_path_factory.mktemp("era5")

    def field(t, la, lo):
        return rng.normal(size=(t, 1, 1)) + 0.1 * rng.normal(size=(t, la, lo))

    dims = ("time", "latitude", "longitude")
    xr.Dataset(
        {k: (dims, field(len(time), len(lat), len(lon))) for k in ("u10", "v10", "tx", "ty", "msl")},
        coords={"time": time, "latitude": lat, "longitude": lon},
    ).to_netcdf(out / "era5_wind_msl.nc")
    early, late = time[time <= "2022-12-01"], time[time >= "2022-01-01"]
    lat15, lon15 = np.arange(36, 55, 1.5), np.arange(6, 45.1, 1.5)
    xr.Dataset(
        {
            "tp_wb2": (("time_wb2", "lat15", "lon15"), field(len(early), len(lat15), len(lon15))),
            "tp_aws": (("time_aws", "latitude", "longitude"), field(len(late), len(lat), len(lon))),
        },
        coords={
            "time_wb2": early,
            "time_aws": late,
            "lat15": lat15,
            "lon15": lon15,
            "latitude": lat,
            "longitude": lon,
        },
    ).to_netcdf(out / "era5_precip.nc")
    return out
