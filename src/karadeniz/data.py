"""Altimetri NetCDF dosyasını yükleme ve zaman eksenleri."""

import numpy as np
import pandas as pd
import xarray as xr


def load_sla(path, var="sla"):
    """Kırpılmış altimetri NetCDF'ini (time, latitude, longitude) yükler; dolgu değerleri NaN olur."""
    ds = xr.open_dataset(path)
    da = ds[var]
    da = da.where(np.abs(da) < 1e5)
    return da.sortby("latitude").sortby("longitude")


def time_axes(da):
    t = pd.DatetimeIndex(da["time"].values)
    return (t.year + (t.month - 1) / 12).to_numpy(), t.month.to_numpy()


def fully_valid(da):
    return da.notnull().all("time").values
