# Yöntem

## Trend ve hata payı

Her hücrenin aylık serisine sabit terim, doğrusal trend, yıllık ve yarıyıllık harmonikler birlikte uydurulur. Yalnızca 400 ayın tamamında verisi olan 13.641 hücre kullanılır. Havza ve bölge ortalamaları enlemin kosinüsüyle ağırlıklandırılır.

Ardışık aylar birbirine benzediği için sıradan regresyon hatayı olduğundan küçük gösterir. Kalıntıların bir aylık otokorelasyonundan (r₁) etkin örnek sayısı hesaplanır ve hata buna göre büyütülür:

```
n_etkin = n (1 - r₁) / (1 + r₁)
hata    = sıradan hata × √(n / n_etkin)
```

Havza ortalamasında 400 ay yaklaşık 56 bağımsız gözleme karşılık gelir. Verilen aralıklar %95 düzeyindedir.

## Bölgeler

Zonguldak, Sinop, Samsun, Trabzon ve Rize için kentin 50 km çevresindeki deniz hücreleri, açık deniz için dört dikdörtgen alan kullanılır. Tanımlar `src/karadeniz/regions.py` içindedir.

İki bölge karşılaştırılırken aralıkların çakışmasına bakılmaz, iki serinin farkının trendi test edilir. Bölgeler ortak dalgalanmaları paylaştığından bu test çok daha duyarlıdır. On kent çifti için çoklu test düzeltmesi yapılmamıştır.

## Kısa vadeli tahmin

1. Trend ve mevsim her hücrede yalnızca 1993-2015 verisinden hesaplanır ve seriden çıkarılır.
2. ConvLSTM, son 12 ayın kalıntı haritalarından 1, 3, 6 ve 12 ay sonrasının kalıntı haritasını tahmin eder. Erken durdurma, eğitim döneminin son 36 başlangıç ayıyla yapılır.
3. Sonuç, trend ve mevsimin üzerine eklenir ve 2016 sonrasında gözlemle karşılaştırılır.

Referanslar: süreklilik (son değer aynen sürer), trend + mevsim ve hücre bazlı AR(2). README'deki tablo tüm hücrelerin hatasını verir. `03_baselines.py` ise havza ortalaması üzerinde çalıştığı için daha düşük hatalar bulur, iki sonuç doğrudan karşılaştırılamaz.

## Uzak yıllar

2030, 2050 ve 2100 değerleri doğrusal trendin uzatılmasıdır, sinir ağı kullanılmaz. Artışlar Nisan 2026'daki kayıt sonuna göredir. Aralık yalnızca trendin belirsizliğini yansıtır; hızlanma, iklim senaryoları ve kıyıdaki düşey kara hareketi hesaba katılmaz.

## Yüzey sıcaklığı

Sıcaklık trendi deniz seviyesiyle aynı dönem (Ocak 1993 - Nisan 2026) ve aynı yöntemle hesaplanır. Tahmin testinde her deniz seviyesi hücresi en yakın sıcaklık hücresiyle eşlenir, 0,1 dereceden uzakta kalan 1.260 hücre dışarıda bırakılır. Bu yüzden AR(2) hatası README'deki tablodan biraz düşüktür (1 ayda 4,97 cm). Farkların %95 aralığı 12 aylık blok bootstrap ile bulunur. Test doğrusal bir model içindir, doğrusal olmayan bir ilişkiyi dışlamaz.

## AR6 senaryoları

Karadeniz'deki yedi mareografın (Poti, Batum, Tuapse, Sivastopol, Köstence, Varna, Burgaz) kara hareketi içermeyen projeksiyonları kullanılır. AR6'nın 2100'e kadar kullandığı yöntem izlenir: 1e ve 2e iş akışlarında orta değer medyanların ortalaması, olası aralık en düşük %17 ile en yüksek %83 değeridir ([açıklama](https://github.com/Rutgers-ESSP/IPCC-AR6-Sea-Level-Projections/blob/main/FAQ.md)). Özet tablo yedi istasyonun ortalamasını verir.

- Türkiye'nin Karadeniz kıyısında AR6 istasyonu yoktur.
- AR6 ekibi, yarı kapalı havzalarda iklim modelleri birbirinden ayrıldığı için dikkatli olunmasını ister. Aralıklar bu yüzden geniştir.
- Senaryoların aralığı %17-83, altimetri trendinin aralığı %95'tir; genişlikleri doğrudan karşılaştırılamaz.

## Sınırlılıklar

- 33 yıllık kayıt, onlarca yıl süren doğal dalgalanmaları trendden ayırmak için kısadır. Trend seçilen döneme duyarlıdır: 1993-2014 için 3,6, 1993-2022 için 1,7 mm/yıl kullanılmıştır. 1999'dan başlatılınca 1,2 ± 2,3 mm/yıl bulunur ve sıfırdan ayırt edilemez.
- Altimetri kıyıya yaklaştıkça güvenilirliğini kaybeder; kent sonuçları yakın denizin ortalamasıdır, mareograf ölçümü değildir.
- ConvLSTM sonuçları kayıtlı çalıştırmaya aittir. Yeniden eğitim, donanım ve kütüphane sürümüne göre küçük farklar verebilir.
