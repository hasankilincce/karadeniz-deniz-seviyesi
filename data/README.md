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

## `sst/`

20 ve 21 numaralı betikler için aylık deniz yüzeyi sıcaklığı. `SST_Detayli_Santigrat_*.xlsx` dosyalarını (beş dosya) `data/sst/` klasörüne koyun.

| | |
|---|---|
| Kaynak | Harita ekibinin hazırladığı aylık ortalamalar; uydu ürününün adı eklenmeli |
| Dönem | Ocak 1993 - Ekim 2026, aylık, 406 ay |
| Izgara | 0,05°; 19.150 hücre tüm aylarda dolu |
| Birim | °C (Kelvin dosyaları da okunur) |
| Kapsam | Azak Denizi yok; 1.260 altimetri hücresinin sıcaklık karşılığı bulunmuyor |

## AR6 deniz seviyesi projeksiyonları

`results/ar6_blacksea.csv` depodadır, indirmeye gerek yoktur. Yeniden üretmek için `pip install -e ".[ar6]"` ve `python scripts/22_ar6_scenarios.py --download` (yaklaşık 1,7 GB indirir).

Kaynak: Garner ve diğerleri (2021), IPCC AR6 Sea Level Projections, sürüm 20210809, [doi:10.5281/zenodo.5914709](https://doi.org/10.5281/zenodo.5914709), CC BY 4.0. Yayınlarda ayrıca IPCC AR6 WG1 Bölüm 9 (Fox-Kemper ve diğerleri, 2021) ve FACTS makalesi (Kopp ve diğerleri, 2023, [doi:10.5194/gmd-16-7461-2023](https://doi.org/10.5194/gmd-16-7461-2023)) kaynak gösterilmelidir.
