# Karadeniz Deniz Seviyesi Analizi

[![CI](https://github.com/hasankilincce/karadeniz-deniz-seviyesi/actions/workflows/ci.yml/badge.svg)](https://github.com/hasankilincce/karadeniz-deniz-seviyesi/actions/workflows/ci.yml)

Uydu altimetrisiyle Karadeniz'de deniz seviyesinin 1993-2026 arasında ne kadar değiştiğini hücre hücre ve bölge bölge hesaplayan, 1-12 ay sonrasını ConvLSTM ile tahmin edip basit istatistiksel modellerle karşılaştıran çalışma. İzmir Kâtip Çelebi Üniversitesi ENG401 disiplinler arası proje dersi kapsamında yürütülüyor.

![Hücre bazlı deniz seviyesi trendi](results/trend_map.png)

## Bulgular

- **Havza ortalaması trendi +2,2 ± 1,8 mm/yıl** (%95 aralık, otokorelasyon düzeltmeli). Hücrelerin %81'inde trend istatistiksel olarak anlamlı.
- **Kıyıda en hızlı artış Samsun'da** (+2,9 ± 1,7), en yavaş Rize'de (+1,6 ± 1,7 mm/yıl). Rize'nin trendi tek başına anlamlı değil, ama iki kent arasındaki fark anlamlı.
- **ConvLSTM, basit AR(2) modelini geçemedi.** Bir ay sonrasında trend+mevsim modelinden belirgin biçimde iyi, altı ay ve sonrasında ise ona üstünlüğü yok.
- **Trend aynı hızla sürerse** 2100'e kadar yaklaşık 16 cm artış (3-29 cm). Bu bir tahmin değil, düz çizgi uzatmasıdır; hızlanma içermez.
- **IPCC AR6 senaryolarında artış daha büyük.** Karadeniz istasyonlarında 2100 orta değeri, 1995-2014'e göre düşük salımda 39, orta salımda 46, yüksek salımda 65 cm. Altimetri trendi aynı başlangıca göre uzatılırsa 21 cm eder.
- **Yüzey sıcaklığı 10 yılda 0,60 ± 0,14 °C artıyor** ve artış bütün hücrelerde anlamlı. Ancak sıcaklığı AR(2) modeline eklemek deniz seviyesi tahminini iyileştirmedi (fark %1'in altında).

![AR6 senaryoları](results/ar6_scenarios.png)

Test dönemi (2016-2026) hatası, RMSE, cm:

| Model | 1 ay | 3 ay | 6 ay | 12 ay |
|---|---:|---:|---:|---:|
| AR(2) | **5,09** | **6,97** | **7,50** | 7,74 |
| ConvLSTM | 5,46 | 7,12 | 7,80 | 7,78 |
| Trend + mevsim | 7,67 | 7,67 | 7,67 | **7,67** |
| Süreklilik | 5,89 | 9,94 | 11,33 | 10,95 |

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

`model` eki PyTorch'u kurar ve yalnızca ConvLSTM için gereklidir. Veri dosyası depoda yoktur, nereye konacağı [data/README.md](data/README.md) içinde yazıyor.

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
| `python scripts/20_sst_trend.py` | Yüzey sıcaklığı trendi, deniz seviyesiyle yan yana harita ve bölge tablosu |
| `python scripts/21_sst_forecast_test.py` | Sıcaklık tahmini iyileştiriyor mu, AR(2) üzerinde test |
| `python scripts/22_ar6_scenarios.py` | IPCC AR6 senaryolarıyla 2030, 2050 ve 2100 |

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
