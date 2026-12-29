"""CMIP6 zos ve zostoga dosyalarından (Le Bars 2021, Zenodo 5347692) Doğu Akdeniz ortalaması: tek küçük CSV."""

import argparse
import os
import re
import tempfile
import zipfile

import numpy as np
import pandas as pd
import xarray as xr

ap = argparse.ArgumentParser()
ap.add_argument("--zip", default="data/cmip6_zos_zostoga_v2.zip")
ap.add_argument("--out", default="data/cmip6_okyanus.csv")
ap.add_argument("--box", type=float, nargs=4, default=[32, 39.5, 20, 34], help="güney kuzey batı doğu")
a = ap.parse_args()

zos, toga = {}, {}
with zipfile.ZipFile(a.zip) as z, tempfile.TemporaryDirectory() as tmp:
    for n, name in enumerate(m for m in z.namelist() if m.endswith(".nc")):
        path = os.path.join(tmp, f"{n}.nc")  # her dosyaya ayrı ad: xarray aynı yolu önbellekten okur
        with z.open(name) as src, open(path, "wb") as dst:
            while part := src.read(1 << 22):
                dst.write(part)
        with xr.open_dataset(path, decode_times=False) as d:
            sc = re.search(r"(historical|ssp\d{3})", os.path.basename(name)).group(1)
            v = d[next(k for k in d.data_vars if "zos" in k.lower())]
            year = np.floor(d.time.values).astype(int)
            if "zostoga" in name:
                for m in v.model.values:
                    toga[str(m), sc] = pd.Series(100 * np.squeeze(v.sel(model=m).values), year)  # m -> cm
            else:
                s, n_, w, e = a.box
                lon = d.lon.values % 360
                box = v.sel(lat=slice(s, n_)).isel(model=0, lon=np.flatnonzero((lon >= w) & (lon <= e))).load()
                box = box.where((abs(box) < 1e4) & (box != 0))  # kara hücreleri bazı modellerde 0 ya da 1e20
                box = box.where(box.notnull().all("time"))
                if int(box.isel(time=0).count()):
                    mean = box.weighted(np.cos(np.deg2rad(box.lat))).mean(("lat", "lon"))
                    zos[str(d.model.values[0]), sc] = pd.Series(mean.values, year)
        os.remove(path)

rows = []
for (model, sc), future in zos.items():
    if sc == "historical" or (model, "historical") not in zos:
        continue
    if (model, sc) not in toga or (model, "historical") not in toga:
        continue
    d = pd.concat([zos[model, "historical"], future])
    t = pd.concat([toga[model, "historical"], toga[model, sc]])
    both = pd.concat([d[~d.index.duplicated()], t[~t.index.duplicated()]], axis=1, keys=["zos_cm", "zostoga_cm"])
    rows.append(both.dropna().assign(model=model, senaryo=sc))
tab = pd.concat(rows).rename_axis("yil").reset_index()[["model", "senaryo", "yil", "zos_cm", "zostoga_cm"]]
tab.round(3).to_csv(a.out, index=False)
print(tab.groupby("senaryo").model.nunique())
