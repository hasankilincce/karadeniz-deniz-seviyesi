# Karadeniz Deniz Seviyesi Analizi

[![CI](https://github.com/hasankilincce/karadeniz-deniz-seviyesi/actions/workflows/ci.yml/badge.svg)](https://github.com/hasankilincce/karadeniz-deniz-seviyesi/actions/workflows/ci.yml)

Uydu altimetrisiyle Karadeniz'de deniz seviyesinin 1993-2026 arasında ne kadar değiştiğini hücre hücre ve bölge bölge hesaplayan, 1-12 ay sonrasını ConvLSTM ile tahmin edip basit istatistiksel modellerle karşılaştıran çalışma. İzmir Kâtip Çelebi Üniversitesi ENG401 disiplinler arası proje dersi kapsamında yürütülüyor.

![Hücre bazlı deniz seviyesi trendi](results/trend_map.png)

## Bulgular

- **Havza ortalaması trendi +2,2 ± 1,8 mm/yıl** (%95 aralık, otokorelasyon düzeltmeli). Hücrelerin %81'inde trend istatistiksel olarak anlamlı.
- **Kıyıda en hızlı artış Samsun'da** (+2,9 ± 1,7), en yavaş Rize'de (+1,6 ± 1,7 mm/yıl). Rize'nin trendi tek başına anlamlı değil, ama iki kent arasındaki fark anlamlı.
- **ConvLSTM, basit AR(2) modelini geçemedi.** Bir ay sonrasında trend+mevsim modelinden belirgin biçimde iyi, altı ay ve sonrasında ise ona üstünlüğü yok.
- **Trend aynı hızla sürerse** 2100'e kadar yaklaşık 16 cm artış (3-29 cm). Bu bir tahmin değil, düz çizgi uzatmasıdır; hızlanma içermez.

Test dönemi (2016-2026) hatası, RMSE, cm:

| Model | 1 ay | 3 ay | 6 ay | 12 ay |
|---|---:|---:|---:|---:|
| AR(2) | **5,09** | **6,97** | **7,50** | 7,74 |
| ConvLSTM | 5,46 | 7,12 | 7,80 | 7,78 |
| Trend + mevsim | 7,67 | 7,67 | 7,67 | **7,67** |
| Süreklilik | 5,89 | 9,94 | 11,33 | 10,95 |

### Ne işe yarıyor?

Her adımın katkısı aynı 124 test ayında ölçüldü. Yüzde, 1 ay sonrası RMSE'deki azalmadır; parantez içi %95 aralık (12 aylık eşli blok bootstrap).

| Adım | Etki | Sonuç |
|---|---:|---|
| Mevsimi modellemek | %7,7 (3,7 … 13,4) | işe yarıyor |
| Doğrusal trendi uzatmak | %2,0 (−27,5 … 18,5) | fark kanıtlanamadı |
| Son iki ayın bilgisini eklemek, AR(2) | %33,6 (25,4 … 40,1) | işe yarıyor |
| AR(2) yerine ConvLSTM (3 eğitimin ortalaması) | −%5,3 (−9,9 … −0,9) | kötüleştiriyor |
| ConvLSTM'de komşu hücreleri kullanmak | %0,8 (−0,7 … 2,2) | fark kanıtlanamadı |
| ConvLSTM'i AR(2)'nin üstüne kurmak | −%0,3 (−0,7 … 0,1) | fark kanıtlanamadı |
| AR(2) yerine gradyan artırmalı ağaç | −%7,0 (−12,3 … −2,2) | kötüleştiriyor |

AR(2)'nin trend + mevsime üstünlüğü 3 aya kadar kanıtlanabiliyor, 6 ve 12 ayda kanıtlanamıyor. Bütün ufuklar: [evidence_steps.csv](results/evidence_steps.csv), farklı test dönemleri: [evidence_folds.csv](results/evidence_folds.csv).

Yöntemin ayrıntıları ve sınırlılıkları: [docs/yontem.md](docs/yontem.md)

## Kurulum

Python 3.11 veya üstü gerekir.

```bash
git clone https://github.com/hasankilincce/karadeniz-deniz-seviyesi.git
cd karadeniz-deniz-seviyesi
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[model,dev]"
```

`model` eki PyTorch ve scikit-learn'ü kurar; yalnızca ConvLSTM ve yöntem karşılaştırması (09, 10) için gereklidir. Veri dosyası depoda yoktur, nereye konacağı [data/README.md](data/README.md) içinde yazıyor.

## Çalıştırma

Komutlar depo kökünden, sırayla çalıştırılır. Çıktılar varsayılan olarak `results/` klasörüne yazılır.

| Betik | Ne yapar |
|---|---|
| `python scripts/01_trend_map.py` | Hücre bazlı trend haritası ve anlamlılık |
| `python scripts/02_regions.py` | Kıyı kentleri ve açık deniz bölgeleri, bölge çiftleri için fark testi |
| `python scripts/03_baselines.py --nc data/yeni_altimetri_verisi.nc` | Havza ortalaması için referans modeller (ekrana yazar) |
| `python scripts/04_convlstm.py --final` | ConvLSTM eğitimi, değerlendirmesi ve gelecek 1-12 ay tahmini |
| `python scripts/05_extrapolate.py` | Trend sürerse 2030, 2050 ve 2100 |
| `python scripts/06_figures_en.py` | Rapor için İngilizce şekiller |
| `python scripts/07_convlstm_regions.py` | ConvLSTM sonuçlarının bölgelere dağılımı |
| `python scripts/08_scenarios.py --gmsl ... --scenarios ...` | Küresel deniz seviyesi ve senaryo eğrileriyle projeksiyon. Girdileri henüz yok, sonuçlarda kullanılmadı |
| `python scripts/09_convlstm_ablation.py` | ConvLSTM'in dört çeşidi, üçer eğitim (dört çekirdekte yaklaşık 40 dakika) |
| `python scripts/10_evidence.py` | Her adımın katkısı ve %95 aralığı |

ConvLSTM eğitimi işlemcide saatler sürebilir. Kayıtlı sonuçların üzerine yazmadan denemek için:

```bash
python scripts/04_convlstm.py --epochs 2 --out outputs/deneme
```

Modelin hücre bazlı sonuçları `results/` içinde olduğundan 07 numaralı betik yeniden eğitim yapmadan çalışır.

## Depo yapısı

```
src/karadeniz/   ortak kod: veri yükleme, trend ve hata payı, bölgeler
scripts/         sırayla çalıştırılan analiz betikleri
results/         tablolar ve şekiller
data/            veri klasörü (içeriği depoya girmez)
docs/            yöntem ve sınırlılıklar
tests/           yapay veriyle çalışan testler
```

## Katkı

Çalışma düzeni için [CONTRIBUTING.md](CONTRIBUTING.md) dosyasına bakın. Analiz kodunun ilk sürümünü Samet ve Irmak Cemre hazırladı.

## Su dengesi, sterik etki ve 2100

Nehir, yağış ve buharlaşma, deniz seviyesindeki aylık oynamanın görülmeyen dönemlerde yaklaşık %50'sini açıklıyor. En güçlü etken nehirler (Tuna ağzı r = 0,59; reanaliz debisi GRDC istasyonuyla r = 0,97 uyumlu). Yüzey sıcaklığıyla ilişki zayıf (r = 0,20) ama 777 hücrenin tamamında pozitif.

| 2100'de artış (cm, 1995-2014'e göre) | IPCC AR6, olduğu gibi | Karadeniz ölçümüyle ağırlıklandırılmış |
|---|---:|---:|
| SSP1-2.6 | 39 (20-59) | 35 (26-45) |
| SSP2-4.5 | 45 (21-69) | 42 (31-55) |
| SSP3-7.0 | 55 (32-79) | 50 (39-63) |
| SSP5-8.5 | 64 (44-86) | 64 (53-76) |

Parantez içi %17-83 aralığıdır. Yöntem geçmiş hızın gelecekle ilişkili kalacağını varsayar; SSP2-4.5 orta değeri su düzeltmesinin seçimine göre 38-47 cm arasında değişir. Ayrıntılar ve sınırlar: [docs/su-dengesi-ve-2100.md](docs/su-dengesi-ve-2100.md).

```bash
pip install -e ".[veri,model]"
python scripts/30_fetch_drivers.py su ruzgar derin ipcc   # data/karadeniz_veri/
python scripts/31_water_balance.py
python scripts/32_sst_correlation.py --oisst <OISST klasörü>
python scripts/33_steric.py
python scripts/34_ar6_constrained.py
python scripts/35_driver_forecast.py
python scripts/36_danube_station.py
python scripts/37_ssp_forcing.py
python scripts/39_basin_projection.py
python scripts/40_validation.py
python scripts/41_basin_forecast.py
python scripts/42_prepare_cmip6.py
python scripts/43_climate_model_ai.py
python scripts/38_convlstm_all_inputs.py --oisst <OISST klasörü>   # 2 çekirdekte yaklaşık 1 saat
```

## Veri kaynağı ve lisans

Altimetri verisi Copernicus Marine Service ürünüdür: [SEALEVEL_EUR_PHY_L4_MY_008_068](https://data.marine.copernicus.eu/product/SEALEVEL_EUR_PHY_L4_MY_008_068/description). Yayınlarda Copernicus'un atıf koşullarına uyulmalıdır.

Kod için henüz bir lisans seçilmedi, tüm hakları yazarlarına aittir.
