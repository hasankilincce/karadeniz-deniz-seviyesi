# Veri

Veri dosyaları büyük oldukları için depoya konmaz, ekip içinde ayrıca paylaşılır. `.gitignore` bu klasördeki her şeyi (bu dosya hariç) dışarıda tutar.

## `era5_wind_msl.nc` ve `era5_precip.nc`

`python scripts/11_fetch_era5.py` üretir; yalnızca `12_weather_test.py` kullanır.

| | |
|---|---|
| Kaynak | ECMWF ERA5. Rüzgâr ve basınç: AWS `nsf-ncar-era5`. Yağış: 2022 sonuna kadar Google `weatherbench2`, sonrası AWS |
| Değişkenler | `u10`, `v10` (m/s); `tx`, `ty`: rüzgâr hızı × bileşen (m²/s²); `msl` (Pa); yağış (mm/gün) |
| Dönem | Ocak 1993 - Nisan 2026, saatlik veriden aylık ortalama (weatherbench2 yağışı 6 saatlik) |
| Alan | 35-55° K, 5-45° D; 0,25°, weatherbench2 yağışı 1,5° |

İki yağış kaynağı 2022'nin 12 ortak ayında uyuşuyor: korelasyon 0,997'nin üstünde, ortalama farkı en çok %1,4.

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
