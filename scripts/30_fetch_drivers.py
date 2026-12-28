"""
Karadeniz projesi: eksik verileri indirir (Ocak 1993 - Nisan 2026, aylık).

  1) sst_aylik.nc              uydu deniz yüzeyi sıcaklığı (°C)            Copernicus Marine
  2) tuzluluk_zos_aylik.nc     yüzey tuzluluğu ve reanaliz deniz seviyesi  Copernicus Marine
  3) su_dengesi.csv            buharlaşma, yağış ve nehir girdisi          Copernicus Marine
  4) era5_su_dengesi.nc        aynı değişkenlerin ERA5 hâli (isteğe bağlı) Copernicus Climate Data Store (CDS)

  5) derin_yillik.nc           derinliğe göre yıllık sıcaklık ve tuzluluk  Copernicus Marine
  6) ruzgar_aylik.nc           aylık rüzgâr gerilmesi                      Copernicus Marine
  7) ipcc_parcalar.npz         IPCC AR6: toplam ve ısınma payı             Google Cloud, hesap gerekmez

Kurulum:   pip install -e ".[veri]"
Çalıştır:  python scripts/30_fetch_drivers.py su           yalnızca biri: su, sst, tuzluluk veya era5
           python scripts/30_fetch_drivers.py gece         ruzgar, derin, tuzluluk ve ipcc arka arkaya
Yarıda kalırsa aynı komutla yeniden çalıştırın; inen yıllar tekrar indirilmez.
"""

import json
import sys
import time
from getpass import getpass
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import xarray as xr

START, END = "1993-01-01", "2026-04-30"
MONTHS = pd.date_range(START, END, freq="MS")
BOX = dict(minimum_longitude=27, maximum_longitude=42, minimum_latitude=40.8, maximum_latitude=47.2)
OUT = Path("data/karadeniz_veri")
TMP = OUT / "ara"

SST_ID = "cmems_SST_BS_SST_L4_REP_OBSERVATIONS_010_022"
SAL_ID = "cmems_mod_blk_phy-sal_my_2.5km_P1M-m"
SSH_ID = "cmems_mod_blk_phy-ssh_my_2.5km_P1M-m"
WATER_ID = "cmems_mod_blk_phy-wflux_my_2.5km_P1M-m"


def save(ds, path, scale):
    """Küçük dosya: değerler int16 olarak sıkıştırılır. Yarım dosya kalmasın diye önce geçici ada yazılır."""
    enc = {
        v: dict(dtype="int16", scale_factor=scale[v], _FillValue=-32768, zlib=True, complevel=5) for v in ds.data_vars
    }
    part = path.with_suffix(".yarim")
    ds.to_netcdf(part, encoding=enc, engine="netcdf4")
    part.replace(path)


def check_months(ds, name):
    missing = MONTHS.difference(pd.DatetimeIndex(ds.time.values))
    if len(missing):
        raise SystemExit(f"{name}: {len(missing)} ay eksik, ilki {missing[0]:%Y-%m}")


def to_month_start(ds):
    return ds.assign_coords(time=pd.DatetimeIndex(ds.time.values).to_period("M").to_timestamp())


def sst():
    import copernicusmarine

    target = OUT / "sst_aylik.nc"
    if target.exists():
        return print("SST zaten var")
    parts = []
    for year in range(1993, 2027):
        f = TMP / f"sst_{year}.nc"
        if not f.exists():
            last = min(pd.Timestamp(f"{year}-12-31"), pd.Timestamp(END))
            print(f"SST {year} iniyor...", flush=True)
            ds = copernicusmarine.open_dataset(
                dataset_id=SST_ID,
                variables=["analysed_sst"],
                start_datetime=f"{year}-01-01",
                end_datetime=f"{last:%Y-%m-%d}T23:59:59",
                **BOX,
            )
            days = (last - pd.Timestamp(f"{year}-01-01")).days + 1
            if ds.sizes["time"] < days - 3:
                print(f"  uyarı: {year} için {days} gün yerine {ds.sizes['time']} gün var")
            x = (ds[["analysed_sst"]].load().resample(time="MS").mean() - 273.15).rename(analysed_sst="sst")
            x.sst.attrs["units"] = "degC"
            save(x, f, {"sst": 0.002})
        parts.append(xr.open_dataset(f).load())
    ds = xr.concat(parts, "time")
    check_months(ds, "SST")
    save(ds.drop_encoding(), target, {"sst": 0.002})
    print("SST tamam")


def salinity():
    import copernicusmarine

    target = OUT / "tuzluluk_zos_aylik.nc"
    if target.exists():
        return print("Tuzluluk zaten var")
    fields = []
    for dataset, var, extra in ((SAL_ID, "so", dict(minimum_depth=0, maximum_depth=2)), (SSH_ID, "zos", {})):
        print(f"{var} iniyor...", flush=True)
        ds = copernicusmarine.open_dataset(
            dataset_id=dataset, variables=[var], start_datetime=START, end_datetime=END, **BOX, **extra
        )
        x = ds[var]
        if "depth" in x.dims:
            x = x.isel(depth=int(np.argmin(np.abs(ds.depth.values))), drop=True)
        # 0,025 dereceden 0,1 dereceye ortalama
        years = [g.load().coarsen(latitude=4, longitude=4, boundary="trim").mean() for _, g in x.groupby("time.year")]
        fields.append(to_month_start(xr.concat(years, "time").rename(var).to_dataset()))
    ds = xr.merge(fields, join="inner", compat="override")
    check_months(ds, "Tuzluluk")
    save(ds.drop_encoding(), target, {"so": 0.002, "zos": 0.0001})
    print("Tuzluluk tamam")


def water():
    """Su akılarının aylık havza ortalaması ve toplamı ile Tuna ağzı kutusundaki toplam. Çıktı küçük bir CSV'dir."""
    import copernicusmarine

    target = OUT / "su_dengesi.csv"
    if target.exists():
        return print("Su dengesi zaten var")
    print("Buharlaşma, yağış ve nehir girdisi iniyor...", flush=True)
    ds = copernicusmarine.open_dataset(dataset_id=WATER_ID, start_datetime=START, end_datetime=END, **BOX)
    names = [v for v in ds.data_vars if {"time", "latitude", "longitude"} <= set(ds[v].dims)]
    print("Değişkenler:")
    for v in names:
        print(f"  {v}: {ds[v].attrs.get('long_name') or ds[v].attrs.get('standard_name')} [{ds[v].attrs.get('units')}]")
    lat, lon = ds.latitude, ds.longitude
    dlat, dlon = float(lat[1] - lat[0]), float(lon[1] - lon[0])
    area = np.deg2rad(dlat) * np.deg2rad(dlon) * 6.371e6**2 * np.cos(np.deg2rad(lat))  # m2
    azov, marmara = (lat > 45.4) & (lon > 34.3), (lat < 41.13) & (lon < 29)
    black_sea = ~azov & ~marmara
    danube = (lat > 44.3) & (lat < 45.7) & (lon > 28.4) & (lon < 30.4)
    rows = []
    for year in range(1993, 2027):
        part = ds[names].sel(time=slice(f"{year}-01-01", f"{year}-12-31"))
        if not part.sizes["time"]:
            continue
        print(f"  {year}", flush=True)
        part = part.load()
        out = {}
        for v in names:
            x = part[v]
            total = (x * area).where(black_sea).sum(("latitude", "longitude"))
            size = (x.notnull() * area).where(black_sea).sum(("latitude", "longitude"))
            out[f"{v}_ortalama"] = (total / size).to_series()
            out[f"{v}_toplam"] = total.to_series()
            out[f"{v}_tuna_toplam"] = (x * area).where(danube).sum(("latitude", "longitude")).to_series()
        rows.append(pd.DataFrame(out))
    table = pd.concat(rows)
    table.index = table.index.to_period("M").astype(str)
    units = "; ".join(f"{v}: {ds[v].attrs.get('long_name')} [{ds[v].attrs.get('units')}]" for v in names)
    with open(target, "w", encoding="utf-8", newline="") as f:
        f.write(f"# {units}. toplam = birim x m2\n")
        table.to_csv(f, index_label="ay")
    print(f"Su dengesi tamam: {len(table)} ay, {table.index[0]} - {table.index[-1]}")


def first_available(ids, **kw):
    """Aynı verinin katalogdaki olası adlarını sırayla dener."""
    import copernicusmarine

    for i, name in enumerate(ids):
        try:
            return copernicusmarine.open_dataset(dataset_id=name, **kw)
        except Exception as err:
            if i == len(ids) - 1:
                raise
            print(f"  {name} açılamadı ({type(err).__name__}), diğer ad deneniyor")


def retry(f, tries=5):
    for k in range(tries):
        try:
            return f()
        except Exception as err:
            if k == tries - 1:
                raise
            print(f"  bağlantı sorunu ({type(err).__name__}), yeniden deneniyor")
            time.sleep(5 * (k + 1))


def wind():
    target = OUT / "ruzgar_aylik.nc"
    if target.exists():
        return print("Rüzgâr zaten var")
    print("Rüzgâr gerilmesi iniyor...", flush=True)
    ds = first_available(["cmems_mod_blk_phy-mflux_my_2.5km_P1M-m"], start_datetime=START, end_datetime=END, **BOX)
    names = [v for v in ds.data_vars if {"time", "latitude", "longitude"} <= set(ds[v].dims)]
    print("  değişkenler:", {v: ds[v].attrs.get("long_name") for v in names})
    parts = []
    for y, g in ds[names].groupby("time.year"):
        print(f"  {y}", flush=True)
        parts.append(retry(g.load).coarsen(latitude=4, longitude=4, boundary="trim").mean())
    out = to_month_start(xr.concat(parts, "time")).drop_encoding().astype("float32")
    out.to_netcdf(target, encoding={v: dict(zlib=True, complevel=5) for v in names}, engine="netcdf4")
    print("Rüzgâr tamam")


def deep():
    """Yıllık 3B sıcaklık ve tuzluluk: 0,2 derece ortalaması ve havza ortalaması profil. Yıl yıl saklanır."""
    target = OUT / "derin_yillik.nc"
    if target.exists():
        return print("Derin su zaten var")
    pre = "cmems_mod_blk_phy-"
    kw = dict(start_datetime=START, end_datetime=END, **BOX)
    t = first_available([pre + "tem_my_2.5km_P1Y-m", pre + "temp_my_2.5km_P1Y-m"], variables=["thetao"], **kw)
    q = first_available([pre + "sal_my_2.5km_P1Y-m"], variables=["so"], **kw)
    lat, lon = t.latitude, t.longitude
    keep = ~((lat > 45.4) & (lon > 34.3)) & ~((lat < 41.13) & (lon < 29))
    weight = np.cos(np.deg2rad(lat)) * keep
    parts = []
    for i in range(min(t.sizes["time"], q.sizes["time"])):
        year = pd.Timestamp(t.time.values[i]).year
        f = TMP / f"derin_{year}.nc"
        if not f.exists():
            print(f"Derin su {year} iniyor...", flush=True)
            a, b = retry(t.thetao.isel(time=i).load), retry(q.so.isel(time=i).load)
            assert pd.Timestamp(b.time.values).year == year, "sıcaklık ve tuzluluk yılları uyuşmuyor"
            out = {}
            for name, x in (("thetao", a), ("so", b)):
                w = weight * x.notnull()
                out[f"{name}_profil"] = (x * weight).sum(("latitude", "longitude")) / w.sum(("latitude", "longitude"))
                out[name] = x.where(keep).coarsen(latitude=8, longitude=8, boundary="trim").mean()
            out["alan"] = (weight * a.notnull()).sum(("latitude", "longitude"))
            d = xr.Dataset({k: v.drop_vars("time", errors="ignore").astype("float32") for k, v in out.items()})
            part = f.with_suffix(".yarim")
            d.expand_dims(yil=[year]).drop_encoding().to_netcdf(part, engine="netcdf4")
            part.replace(f)
        parts.append(xr.open_dataset(f).load())
    ds = xr.concat(parts, "yil").drop_encoding()
    enc = {k: dict(zlib=True, complevel=5) for k in ds.data_vars}
    for k in ("thetao", "so"):
        enc[k] |= dict(dtype="int16", scale_factor=0.001, _FillValue=-32768)
    ds.to_netcdf(target, encoding=enc, engine="netcdf4")
    print(f"Derin su tamam: {int(ds.yil[0])}-{int(ds.yil[-1])}")


AR6 = "https://storage.googleapis.com/ar6-lsl-simulations-public-standard/tide-gauges/"
GAUGES = {"Poti": 41, "Sivastopol": 42, "Batum": 51, "Tuapse": 215, "Burgaz": 317, "Varna": 318, "Kostence": 379}


def ar6_store(path):
    """Deponun ilk örnek parçasından yedi istasyonun 2020-2100 değerleri: (örnek, yıl, istasyon), mm."""
    import numcodecs

    def get(key):
        with urlopen(AR6 + path + "/" + key, timeout=600) as r:
            return r.read()

    meta = json.loads(retry(lambda: get(".zmetadata")))["metadata"]

    def chunk(name, key):
        z = meta[f"{name}/.zarray"]
        assert not z.get("filters"), "beklenmeyen zarr filtresi"
        raw = retry(lambda: get(f"{name}/{key}"))
        if z["compressor"]:
            raw = numcodecs.get_codec(z["compressor"]).decode(raw)
        return np.frombuffer(raw, dtype=z["dtype"]).reshape(z["chunks"], order=z["order"])

    def full(name):
        z = meta[f"{name}/.zarray"]
        n = -(-z["shape"][0] // z["chunks"][0])
        return np.concatenate([chunk(name, str(i)) for i in range(n)])[: z["shape"][0]]

    var = "sea_level_change"
    z, dims = meta[f"{var}/.zarray"], meta[f"{var}/.zattrs"]["_ARRAY_DIMENSIONS"]
    assert dims == ["samples", "years", "locations"], dims
    years, loc = full("years"), full("locations")
    n_year = int((years <= 2100).sum())
    pos = [int(np.flatnonzero(loc == i)[0]) for i in GAUGES.values()]
    size = z["chunks"][2]
    blocks = []
    for j in range(-(-n_year // z["chunks"][1])):
        loaded = {k: chunk(var, f"0.{j}.{k}") for k in {p // size for p in pos}}
        blocks.append(np.stack([loaded[p // size][:, :, p % size] for p in pos], -1))
    return years[:n_year], np.concatenate(blocks, 1)[:, :n_year].astype("float32")


def ipcc():
    """Toplam (iki iş akışı) ve okyanus ısınması + akıntı payı. Buzul ve kara suyu payı ikisinin farkıdır."""
    target = OUT / "ipcc_parcalar.npz"
    if target.exists():
        return print("IPCC zaten var")
    out = {"istasyon": np.array(list(GAUGES))}
    for sc in ("ssp126", "ssp245", "ssp370", "ssp585"):
        for name, path in (
            ("toplam_1e", f"full_sample_workflows_novlm/wf_1e/{sc}/total-workflow.zarr"),
            ("toplam_2e", f"full_sample_workflows_novlm/wf_2e/{sc}/total-workflow.zarr"),
            ("okyanus", f"full_sample_components/oceandynamics-tlm-oceandynamics-{sc}_localsl.zarr"),
        ):
            f = TMP / f"ipcc_{sc}_{name}.npz"
            if not f.exists():
                print(f"IPCC {sc} {name} iniyor...", flush=True)
                years, x = ar6_store(path)
                part = TMP / "ipcc_yarim.npz"
                np.savez_compressed(part, yil=years, x=x)
                part.replace(f)
            with np.load(f) as d:
                out["yil"], out[f"{sc}_{name}"] = d["yil"], d["x"].mean(-1)  # istasyon ortalaması
                out[f"{sc}_{name}_istasyon_medyan"] = np.median(d["x"], 0)
    np.savez_compressed(target, **out)
    print("IPCC tamam")


def era5():
    import cdsapi

    target = OUT / "era5_su_dengesi.nc"
    if target.exists():
        return print("ERA5 zaten var")
    if (Path.home() / ".cdsapirc").exists():
        client = cdsapi.Client()
    else:
        print("CDS anahtarı: https://cds.climate.copernicus.eu/how-to-api (yazarken ekranda görünmez, kaydedilmez)")
        client = cdsapi.Client(url="https://cds.climate.copernicus.eu/api", key=getpass("Anahtar: ").strip())
    parts = []
    jobs = [("1993_2009", range(1993, 2010), 12), ("2010_2025", range(2010, 2026), 12), ("2026", [2026], 4)]
    for name, years, n in jobs:
        f = TMP / f"era5_{name}.nc"
        if not f.exists():
            print(f"ERA5 {name} isteniyor, sırada bekleyebilir...", flush=True)
            part = f.with_suffix(".yarim")
            client.retrieve(
                "reanalysis-era5-single-levels-monthly-means",
                {
                    "product_type": ["monthly_averaged_reanalysis"],
                    "variable": ["evaporation", "total_precipitation", "runoff"],
                    "year": [str(y) for y in years],
                    "month": [f"{m:02d}" for m in range(1, n + 1)],
                    "time": ["00:00"],
                    "area": [55, 5, 35, 45],  # kuzey, batı, güney, doğu: Karadeniz ve Tuna havzası
                    "data_format": "netcdf",
                    "download_format": "unarchived",
                },
                str(part),
            )
            part.replace(f)
        d = xr.open_dataset(f, engine="netcdf4").load()
        if "valid_time" in d.dims:
            d = d.rename(valid_time="time")
        parts.append(to_month_start(d[["e", "tp", "ro"]].reset_coords(drop=True)))
    ds = xr.concat(parts, "time")
    check_months(ds, "ERA5")
    ds.to_netcdf(target, encoding={v: dict(dtype="float32", zlib=True) for v in ds.data_vars}, engine="netcdf4")
    print("ERA5 tamam")


JOBS = {
    "su": water,
    "sst": sst,
    "tuzluluk": salinity,
    "ruzgar": wind,
    "derin": deep,
    "ipcc": ipcc,
    "era5": era5,
}
NIGHT = ["ruzgar", "derin", "tuzluluk", "ipcc"]

if __name__ == "__main__":
    chosen = sys.argv[1:] or ["gece"]
    if chosen == ["gece"]:
        chosen = NIGHT
    if set(chosen) - set(JOBS):
        raise SystemExit("Seçenekler: gece, " + ", ".join(JOBS) + "")
    TMP.mkdir(parents=True, exist_ok=True)
    failed = []
    for name in chosen:
        try:
            JOBS[name]()
        except (Exception, SystemExit) as err:
            failed.append(name)
            print(f"\n{name} indirilemedi: {err}\n")
    print(f"\nDosyalar: {OUT.resolve()}")
    print("Eksik kalan: " + ", ".join(failed) if failed else "Hepsi tamam.")
