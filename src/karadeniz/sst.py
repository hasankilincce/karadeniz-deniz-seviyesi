"""Aylık deniz yüzeyi sıcaklığı (SST) Excel dosyalarını okuma ve altimetri ızgarasına taşıma."""

from pathlib import Path

import numpy as np
import pandas as pd
from python_calamine import CalamineWorkbook
from scipy.spatial import cKDTree

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def load_sst(folder):
    """Klasördeki `SST_Detayli*.xlsx` dosyalarını birleştirir (her sayfa bir yıl, sütunlar aylar).

    Döner: ay başlangıçları (T,), enlem (N,), boylam (N,), sıcaklık °C (T, N). Kara hücreleri atılır.
    """
    files = sorted(Path(folder).glob("SST_Detayli*.xlsx"))
    if not files:
        raise FileNotFoundError(f"{folder} içinde SST_Detayli*.xlsx yok")
    fields, grid = {}, None
    for path in files:
        book = CalamineWorkbook.from_path(path)
        for sheet in (s for s in book.sheet_names if s.isdigit()):
            rows = book.get_sheet_by_name(sheet).to_python()
            df = pd.DataFrame(rows[1:], columns=rows[0])
            df = df[pd.to_numeric(df["lat"], errors="coerce").notna()]  # son satır ortalamadır
            g = df[["lat", "lon"]].astype(float).round(3).to_numpy()
            if grid is None:
                grid = g
            elif not np.array_equal(g, grid):
                raise ValueError(f"Izgara diğer yıllardan farklı: {path.name}, {sheet}")
            for col in df.columns.intersection(MONTHS):
                stamp = pd.Timestamp(int(sheet), MONTHS.index(col) + 1, 1)
                fields[stamp] = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
    time = pd.DatetimeIndex(sorted(fields))
    if not time.equals(pd.date_range(time[0], time[-1], freq="MS")):
        raise ValueError("SST serisinde eksik ay var")
    values = np.array([fields[t] for t in time])
    if np.nanmedian(values) > 100:  # Kelvin
        values -= 273.15
    sea = np.isfinite(values).all(0)
    return time, grid[sea, 0], grid[sea, 1], values[:, sea]


def nearest_cells(lat, lon, target_lat, target_lon, max_deg=0.1):
    """Her hedef hücreye en yakın kaynak hücrenin sırası ve `max_deg` içinde olup olmadığı."""
    k = np.cos(np.deg2rad(44))
    dist, index = cKDTree(np.c_[lat, np.asarray(lon) * k]).query(np.c_[target_lat, np.asarray(target_lon) * k])
    return index, dist <= max_deg
