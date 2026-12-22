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

## Adımların katkısını ölçme

`09_convlstm_ablation.py` ve `10_evidence.py` her seferinde tek bir şeyi değiştirip hatayı aynı hücrelerde ve aynı 124 test ayında ölçer. İki yöntemin farkı, aylık ortalama kare hatalar 12 aylık bloklar hâlinde 5.000 kez yeniden örneklenerek sınanır. %95 aralık sıfırı içeriyorsa fark kanıtlanmış sayılmaz.

- ConvLSTM çeşitleri üç farklı başlangıçla eğitilir ve tahminlerinin ortalaması alınır. Süre için ağ 0,125 derecelik ızgarada çalışır; hata özgün hücrelerde hesaplanır. Bu sadeleştirmenin kendisi yaklaşık 0,2 cm'lik (RMS) ayrıntı kaybettirir. İlk eğitimin hatası kayıtlı tam çözünürlüklü çalıştırmayla uyuşur (1 ayda 5,45 ve 5,46 cm).
- EOF sayısı ve ridge cezası, test döneminden değil eğitim döneminin son 36 başlangıç ayından seçilir. Ağaç modelinin ayarları taranmamıştır.
- 124 ay yalnızca on kadar bağımsız blok demektir, küçük farklar bu sınavla gösterilemeyebilir. Çoklu karşılaştırma düzeltmesi yapılmamıştır; sıfıra yakın biten aralıklar temkinli okunmalıdır.
- Farklı test dönemlerinde doğrusal trendi eklemek dört dönemin üçünde hatayı artırmıştır. Bu, yükseliş olmadığını değil, geçmiş hızın ileriye her zaman taşınamadığını gösterir. Bu karşılaştırmaya anlamlılık testi uygulanmamıştır.

## Uzak yıllar

2030, 2050 ve 2100 değerleri doğrusal trendin uzatılmasıdır, sinir ağı kullanılmaz. Artışlar Nisan 2026'daki kayıt sonuna göredir. Aralık yalnızca trendin belirsizliğini yansıtır; hızlanma, iklim senaryoları ve kıyıdaki düşey kara hareketi hesaba katılmaz.

## Sınırlılıklar

- 33 yıllık kayıt, onlarca yıl süren doğal dalgalanmaları trendden ayırmak için kısadır. Trend seçilen döneme duyarlıdır: 1993-2014 için 3,6, 1993-2022 için 1,7 mm/yıl kullanılmıştır.
- Altimetri kıyıya yaklaştıkça güvenilirliğini kaybeder; kent sonuçları yakın denizin ortalamasıdır, mareograf ölçümü değildir.
- ConvLSTM sonuçları kayıtlı çalıştırmaya aittir. Yeniden eğitim, donanım ve kütüphane sürümüne göre küçük farklar verebilir.
