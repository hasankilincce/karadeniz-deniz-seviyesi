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
