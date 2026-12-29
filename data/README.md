# Veri

Veri dosyaları büyük oldukları için depoya konmaz, ekip içinde ayrıca paylaşılır. `.gitignore` bu klasördeki her şeyi (bu dosya hariç) dışarıda tutar.

## `yeni_altimetri_verisi.nc`

Dosyayı bu klasöre aynı adla koyun. Betikler onu `data/yeni_altimetri_verisi.nc` yolunda arar, başka bir yol için `--nc` kullanılır.

| | |
|---|---|
| Kaynak | Copernicus Marine Service, [SEALEVEL_EUR_PHY_L4_MY_008_068](https://data.marine.copernicus.eu/product/SEALEVEL_EUR_PHY_L4_MY_008_068/description), sürüm vNov2024 |
| Değişken | `sla`: deniz seviyesi anomalisi, metre, 1993-2012 ortalamasına göre |
| Dönem | Ocak 1993 - Nisan 2026, aylık, 400 ay |
| Alan | 41,03-46,97° K, 27,28-41,97° D |
| Izgara | 0,0625°, 96 × 236 hücre; 13.641 hücre tüm aylarda dolu |
| Boyut | 36 MB |
| SHA-256 | `281df744a6e6e519c06f2118ca9b3a89734f270d740d87a06b634f1e04d57206` |

Doğru dosyayı kullandığınızı kontrol etmek için:

```bash
sha256sum data/yeni_altimetri_verisi.nc       # Windows: certutil -hashfile data\yeni_altimetri_verisi.nc SHA256
```

## `karadeniz_veri/`

`python scripts/30_fetch_drivers.py su ruzgar derin tuzluluk ipcc` komutu indirir. Copernicus Marine hesabı gerekir, IPCC için gerekmez.

| Dosya | Kaynak | Dönem | Birim |
|---|---|---|---|
| `su_dengesi.csv` | BLKSEA_MULTIYEAR_PHY_007_004, su akıları | 1993-01 - 2025-05 (son iki ay boş) | kg m⁻² s⁻¹; toplamlar kg s⁻¹ |
| `ruzgar_aylik.nc` | aynı ürün, momentum akıları | 1993-01 - 2025-07 | N m⁻² |
| `derin_yillik.nc` | aynı ürün, yıllık `thetao`, `so` | 1993 - 2024 | °C, PSU |
| `tuzluluk_zos_aylik.nc` | aynı ürün, yüzey `so` ve `zos` | 1993-01 - 2026-04 | PSU, m |
| `ipcc_parcalar.npz` | IPCC AR6 mareograf örnekleri, düşey kara hareketi hariç | 2020 - 2100 | mm |

## `oisst_v21/`

NOAA OISST v2.1, günlük, 0,25°, yılda bir dosya (1993-2024), °C. Harita ekibinin `KARADENİZ-SSP` klasöründen.

## Tuna debisi ve SSP zorlaması

| Dosya | Kaynak | Not |
|---|---|---|
| `6742900_Q_Month.txt` | GRDC, Ceatal Izmail, [Zenodo 23587317](https://zenodo.org/records/23587317), zip içindeki `Monthly/` klasörü | 1991-2025, m³/s; 2022-2024 eksik. Ölçümün sahibi INHGA (Romanya); lisans koşullarına bakın, ham veriyi depoya koymayın |
| `blacksea_ml_basin_monthly_summary_1980_2100.parquet` | Harita ekibinin `KARADENİZ-SSP/data/ml_cube` klasörü | Yalnızca toplam etkin ışınımsal zorlama (`erf_total_wm2`) kullanılır |

## Denetim verileri

| Dosya | Kaynak |
|---|---|
| `HUST-Mascon-V01_200204-202512.nc` | GRACE/GRACE-FO aylık mascon, [Zenodo 24652846](https://doi.org/10.5281/zenodo.24652846), CC BY 4.0 |
| `SLSAOv3.nc` | PSMSL yıllık mareograf, ters barometre düzeltmesi ve uydu, [Zenodo 17189779](https://doi.org/10.5281/zenodo.17189779), CC BY 4.0 |
| `cmip6_zos_zostoga_v2.zip` | CMIP6 zos ve zostoga (4,9 GB), [Zenodo 5347692](https://doi.org/10.5281/zenodo.5347692), CC BY 4.0; `42_prepare_cmip6.py` ile küçük CSV'ye çevrilir |
