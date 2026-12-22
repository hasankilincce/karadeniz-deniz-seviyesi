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

### Hava verisi tahmini iyileştiriyor mu?

Evet, 1 ay sonrası için belirgin biçimde. AR(2)'ye son iki ayın rüzgâr, basınç ve yağışı (ERA5) eklenince hata **5,09 cm'den 3,33 cm'ye** iniyor. RMSE'deki azalma, AR(2)'ye göre:

| Modele verilen hava | 1 ay | 3 ay | 6 ay | 12 ay |
|---|---:|---:|---:|---:|
| Son iki ay (gerçek tahminde kullanılabilir) | **%34,6** (29,1 … 39,5) | %5,9 (2,4 … 8,6) | %0,6 (0,0 … 1,1) | −%1,3 (−4,2 … 2,0) |
| Hedef aya kadar her ay (üst sınır, tahmin değildir) | %40,3 (35,3 … 44,7) | %45,3 (38,9 … 50,3) | %42,4 (35,8 … 47,4) | %15,6 (−0,2 … 30,8) |

![Hava verisinin katkısı](results/weather_test.png)

Deniz seviyesi havaya bir ay gecikmeyle karşılık veriyor: yalnız hedef ayın havasını bilmek 1 ay sonrası için %1,5 kazandırıyor. 3 ay ve sonrasında asıl eksik, aradaki ayların henüz yaşanmamış havası.

Aynı hava verisi ConvLSTM'e de verildi (son 12 ay, üç eğitimin ortalaması). 1 ay sonrası RMSE:

| Model | Havasız | Havalı |
|---|---:|---:|
| AR(2) | 5,09 | **3,33** |
| ConvLSTM | 5,36 | 4,77 |
| AR(2)'nin üstüne ConvLSTM düzeltmesi | 5,11 | 3,34 |

Hava verisi ConvLSTM'i de iyileştiriyor (%11,0; 6,0 … 17,0), ama aynı veriyi alan AR(2) belirgin biçimde önde. ConvLSTM onun üstüne kanıtlanabilir bir katkı yapmıyor. Tablolar: [weather_convlstm.csv](results/weather_convlstm.csv), [weather_test.csv](results/weather_test.csv), [weather_test_folds.csv](results/weather_test_folds.csv).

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

`hava` eki ERA5 indirme betiğinin (11) paketlerini ekler: `pip install -e ".[hava]"`. `model` eki PyTorch ve scikit-learn'ü kurar; yalnızca ConvLSTM ve yöntem karşılaştırması (09, 10) için gereklidir. Veri dosyası depoda yoktur, nereye konacağı [data/README.md](data/README.md) içinde yazıyor.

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
| `python scripts/11_fetch_era5.py` | ERA5 aylık rüzgâr, basınç ve yağışını `data/` içine indirir (yaklaşık 75 GB okur) |
| `python scripts/09_convlstm_ablation.py --variants hava hava_uzerine` | Hava verili ConvLSTM, üçer eğitim (dört çekirdekte yaklaşık 15 dakika); 11'den sonra, 12'den önce |
| `python scripts/12_weather_test.py` | Hava verisinin tahmine katkısı ve üst sınırı (yaklaşık 4 dakika) |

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

## Veri kaynağı ve lisans

Altimetri verisi Copernicus Marine Service ürünüdür: [SEALEVEL_EUR_PHY_L4_MY_008_068](https://data.marine.copernicus.eu/product/SEALEVEL_EUR_PHY_L4_MY_008_068/description). Yayınlarda Copernicus'un atıf koşullarına uyulmalıdır.

Kod için henüz bir lisans seçilmedi, tüm hakları yazarlarına aittir.
