"""Kıyı ve açık deniz bölgeleri, bölge maskeleri ve alan ortalaması."""

import numpy as np

from karadeniz.data import fully_valid

# Kıyı noktaları (enlem, boylam) -> yarıçap içindeki DENİZ hücreleri
POINTS = {
    "Zonguldak": (41.45, 31.80),
    "Sinop": (42.03, 35.15),
    "Samsun": (41.29, 36.33),
    "Trabzon": (41.00, 39.72),
    "Rize": (41.02, 40.50),
}
# Açık deniz kutuları (lat0, lat1, lon0, lon1) — haritada kontrol edip gerekirse değiştirin
BOXES = {
    "Bati acik deniz": (42.0, 44.0, 29.5, 32.0),
    "Dogu acik deniz": (42.0, 43.5, 36.0, 39.0),
    "Merkez acik deniz": (43.0, 44.0, 33.0, 35.5),
    "Kuzeybati sig": (44.5, 46.0, 30.0, 33.5),
}


def weighted_mean_series(da, mask2d):
    """cos(enlem) ağırlıklı alan ortalaması; yalnızca tüm aylarda geçerli hücreler."""
    mask2d = mask2d & fully_valid(da)
    A = da.values
    w = np.cos(np.deg2rad(da.latitude.values))[:, None] * np.ones(A.shape[2])[None, :]
    w = w * mask2d
    if w.sum() == 0:
        return np.full(A.shape[0], np.nan), 0
    return np.nansum(np.where(mask2d, A, 0) * w, axis=(1, 2)) / w.sum(), int(mask2d.sum())


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.deg2rad(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def region_masks(LAT, LON, radius_km=50, basin=None):
    """Bölge adı -> 2B maske. `basin` verilirse ilk sıraya bu adla tüm havza eklenir."""
    masks = {basin: np.ones(LAT.shape, bool)} if basin else {}
    for k, (la, lo) in POINTS.items():
        masks[k] = haversine_km(LAT, LON, la, lo) <= radius_km
    for k, (la0, la1, lo0, lo1) in BOXES.items():
        masks[k] = (LAT >= la0) & (LAT <= la1) & (LON >= lo0) & (LON <= lo1)
    return masks
