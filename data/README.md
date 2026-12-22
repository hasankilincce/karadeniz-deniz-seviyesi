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
