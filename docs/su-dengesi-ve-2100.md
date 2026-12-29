# Su dengesi, sterik etki ve 2100 tahmini

Havza ortalamasına Azak Denizi ve Marmara dahil değildir. Korelasyonlarda mevsim ve doğrusal trend çıkarılmıştır; aralıklar iki serinin otokorelasyonuna göre genişletilir.

## Su dengesi (`31_water_balance.py`)

Akılar BLKSEA_MULTIYEAR_PHY_007_004 reanalizinden gelir, 1993-01 - 2025-05. Açıklanan oran, 0-3 ay önceki akılarla, dörder yıllık dönemler sırayla dışarıda bırakılarak ölçülür: %50.

Su etkisi ayıklanmamış yıllık trend 2,45 ± 1,75 mm/yıl (1993-2024). Nehir ve yağış ayıklanınca 3,38 ± 1,07, buharlaşma da eklenince 2,91 ± 1,46. Aradaki fark hangi akıların seçildiğine bağlıdır, bu yüzden "yaklaşık 3 mm/yıl" denmelidir.

- Nehir girdisi reanalizin zorlamasıdır. Tuna payı istasyon ölçümüyle denetlendi (aşağıda). Tuna dışındaki nehirler yıldan yıla neredeyse hiç değişmez.
- Buharlaşmanın yıllık katsayısı fiziksel beklentinin tersine pozitiftir ve anlamlı değildir; ısınmayla birlikte arttığı için etkisi ayrılamıyor olabilir.
- Boğaz akışı modelde yoktur.

### Tuna istasyonu (`36_danube_station.py`)

Reanalizdeki Tuna debisi, GRDC'nin Ceatal Izmail istasyonuyla karşılaştırıldı (353 ortak ay). Ortalamalar 6447 ve 6441 m³/s; mevsim ve trend çıkarılınca r = 0,97. Ölçümle deniz seviyesi arasındaki ilişki reanalizdekiyle aynıdır (aynı aylarda ikisi de 0,63).

İstasyonun ölçtüğü aylarda reanaliz yerine ölçüm konunca açıklanan oran %50'den %51'e, su etkisi ayıklanmış trend 2,91'den 2,72 mm/yıl'a değişir. Ana sonuçlarda reanaliz serisi kullanılmaya devam eder, çünkü istasyonda 2022-2024 eksiktir. En büyük fark 2021'dedir: ölçüm 6028, reanaliz 4932 m³/s. Reanalizin 2021 sonrası bu yüzden ihtiyatla kullanılmalıdır.

## SST (`32_sst_correlation.py`)

NOAA OISST v2.1, 1993-2024. Havza r = 0,20 [0,06, 0,33]; hücrelerin %80'inde anlamlı. Çoklu karşılaştırma düzeltmesi yapılmamıştır.

## Sterik etki (`33_steric.py`)

Yıllık havza profillerinden TEOS-10 ile. İlk 200 m için ısınma +0,80 ± 0,15, tuzlanma -1,54 ± 1,84 mm/yıl. Tuzluluk trendi belirsizdir ve reanalizdeki kaymalardan etkilenmiş olabilir. Kapalı bir denizde tatlı su değişimi hem kütleyi hem tuzluluğu etkilediği için halosterik terim su dengesinden bağımsız sayılmamalıdır.

## 2030-2100 (`34_ar6_constrained.py`)

AR6'nın 1e ve 2e iş akışlarından senaryo başına 10.000 örnek (yedi mareografın ortalaması, düşey kara hareketi hariç), 2004,5-2020 hızının su etkisi ayıklanmış uydu trendine uygunluğuna göre ağırlıklandırılır. Ana sonuç üç akımlı düzeltmeyi kullanır; diğer seçenekler tabloda verilir.

- Örneklerde geçmiş hız ile 2100 değeri güçlü ilişkilidir (r = 0,85-0,91). Daralma bu ilişkiden gelir ve ilişkinin gerçek dünyada da geçerli olduğunu varsayar.
- Altimetri mutlak, AR6 göreli deniz seviyesidir; küçük tanım farkları için hataya 0,3 mm/yıl eklenmiştir.
- Buz tabakalarındaki düşük güvenli hızlı süreçler kapsam dışıdır.
- 2100 için bağımsız doğrulama yoktur.

### Bağımsız kontrol: SSP iklim zorlaması (`37_ssp_forcing.py`)

IPCC'nin deniz seviyesi tahminlerini kullanmaz. SSP'lerin toplam ışınımsal zorlamasından iki katmanlı enerji dengesiyle küresel ısınma hesaplanır, yükselme hızı ısınmayla orantılı kabul edilir ve katsayı 1993-2024 uydu verisinden bulunur. SSP2-4.5 için 2100 değeri 44 cm (%95: 11-78), su etkisi ayıklanınca 55 cm (28-83).

Bu bir tutarlılık kontrolüdür, ana sonuç değildir. Seviye doğrudan zorlamaya bağlanınca aynı senaryo 16 cm verir ve 32 yıllık veri bu biçimleri birbirinden ayıramaz: görülmeyen yıllardaki hata bütün biçimlerde düz trendinkine yakındır (`ssp_forcing_skill.csv`). Aralıklar yalnızca katsayının hatasını içerir, model biçiminin belirsizliğini içermez.

## Bir ay sonrası (`35_driver_forecast.py`)

AR(2) 5,11 cm; su akılarıyla 4,22; rüzgâr gerilmesiyle 4,10; ikisiyle 3,78 cm (test 2016-01 - 2025-05). ERA5 rüzgâr, basınç ve yağış kullanan modelin 3,33 cm'sini geçmez. 3 ay ve sonrasında kazanç gösterilemez.

## Bütün veriler yapay zekâ modelinde (`38_convlstm_all_inputs.py`)

ConvLSTM'e deniz seviyesinin yanında rüzgâr gerilmesi, SST, tuzluluk, nehir, yağış ve buharlaşma birlikte verildi (eğitim 1993-2015, test 2016-01 - 2024-12, üç tohumun ortalaması). Bir ay sonrası için RMSE:

| Model | cm |
|---|---:|
| AR(2) | 5,08 |
| ConvLSTM, yalnız deniz seviyesi | 5,24 |
| ConvLSTM + bütün veriler | 5,58 |
| AR(2) + bütün veriler (doğrusal) | 4,19 |
| Doğrusal model + ConvLSTM düzeltmesi | 4,04 |

- Bütün verileri doğrudan ağa vermek işe yaramıyor; tohumlar arasında hata 5,06 ile 6,36 cm arasında oynuyor.
- Ağ, doğrusal modelin hatasını düzeltince %3,5 (%95: 1,3-5,3) kazandırıyor. Aralık tohum belirsizliğini içermez, ama üç tohumun üçü de doğrusal modelden iyi.
- 3 ve 6 ayda kanıtlanabilir kazanç yok; 12 ayda bütün verili doğrusal model ve düzeltmesi AR(2)'den kötü.
- Basınç bu denemede yoktur. ERA5 rüzgâr, basınç ve yağış kullanan modelin 3,33 cm'si hâlâ en iyi sonuçtur; test dönemi Nisan 2026'da bittiği için karşılaştırma birebir değildir.

## Bütün Karadeniz için tek değer (`39_basin_projection.py`)

Havza ortalamasından ilk uydunun (TOPEX-A) kayması çıkarılır: Ocak 1993 - Temmuz 1995 arası -1, Ağustos 1995 - Şubat 1999 arası +3 mm/yıl (Ablain vd. 2017; WCRP 2018). 1993-2022 trendi 1,80'den 1,55 mm/yıl'a iner. Copernicus'un resmî Karadeniz değeri aynı dönem için 1,40 ± 0,83'tür; o seride buzul sonrası kara hareketi (GIA) de düzeltilir, burada düzeltilmez. Trend dönem seçimine duyarlıdır (`basin_trend.csv`): 1993-2024 için 2,23 ± 1,81, 2003-2023 için 1,07 ± 3,06.

Düzeltilmiş trend ve üç akım ayıklanınca SSP2-4.5 için artış 2030'da 8, 2050'de 16, 2100'de 41 cm (%17-83: 29-54). Su etkisi ayıklanmazsa 2100 değeri 36 cm olur. **Bu tablo (`basin_projection.csv`) `ar6_constrained.csv` yerine kullanılmalıdır.** Kaymanın küresel yaklaşığı kullanıldı; Karadeniz'deki gerçek değeri bilinmiyor.

## Bağımsız denetim (`40_validation.py`)

- **GRACE:** Havza ortalamasıyla su kütlesinin aylık oynamaları çok benzer (r = 0,90; %95: 0,85-0,94). Kütle trendi -0,4 ± 1,6 mm/yıl; Karadeniz küçük olduğu için karadaki su kaybı sinyale sızar, trend yorumlanmamalıdır. Yayımlanmış mascon çözümleri de -1,6 ile +2,1 arasında değişir (GJI 2025, ggaf316).
- **Kıyı istasyonu:** Tuapse (PSMSL 215) ile en yakın uydu hücresi, trend çıkarılmış yıllık r = 0,89. Tek istasyondur.
- **Tuzlanma:** 1993-2002'de halosterik etki +3,0 ± 1,9, 2003-2023'te -3,0 ± 0,6 mm/yıl (200 m). İşaret dönemle değişiyor; bütün dönem için belirsiz çıkmasının nedeni budur. 2003 sonrasındaki sonuç GJI 2025 ile aynı yöndedir.

## Havza ortalamasının tahmini (`41_basin_forecast.py`)

2009-2024'te dört ayrı dörder yıllık test. 1 ay sonrası RMSE: takvim+trend 6,82, AR(2) 4,45, AR(2) + rüzgâr, su akıları ve ERA5-Land **2,94** cm (dönemlere göre 2,64-3,44). LSTM 5,71, bütün verili LSTM 4,58, doğrusal model + LSTM düzeltmesi 2,96 cm. 3 ayda kazanç %3,7 (1,3-5,9); 6 ve 12 ayda kanıtlanamıyor.

## 2100 için yapay zekâ (`42_prepare_cmip6.py`, `43_climate_model_ai.py`)

Gözlenen 32 yıl geleceği öğretemez; iklim modelleri öğretebilir. 20 CMIP6 modelinin üç senaryodaki (SSP1-2.6, 2-4.5, 5-8.5) 60 benzetiminde küçük bir sinir ağı, 1993-2024 deniz seviyesinden ve senaryonun ısınmasından 2030-2100 değerini öğrenir. Sınamada her seferinde bir model ailesi (12 aile) bütünüyle dışarıda bırakılır. Karadeniz'in modellerdekinden büyük oynaklığı, eğitimde gürültü eklenerek taklit edilir.

2100 için RMSE: eğimi uzatma 13,6; senaryo ortalaması 8,4; ridge 6,7; **yapay zekâ 6,2 cm**. Kazanç eğimi uzatmaya göre %54 (38-68), ridge'e göre %7 (3-11), senaryo ortalamasına göre %26 (-2-40; kanıtlanmış değil).

Uydu ölçümüne uygulanınca (TOPEX-A kayması, su akıları ve kara buzu payı çıkarılarak) ve AR6'nın kara buzu payı eklenince 2100 artışı SSP1-2.6 / 2-4.5 / 3-7.0 / 5-8.5 için 37, 47, 55, 66 cm; SSP2-4.5'in %17-83 aralığı 37-59.

Sınırlar: Bu ızgarada çoğu modelde Karadeniz yoktur, Doğu Akdeniz ve Ege kullanıldı. Yapay zekâ yalnızca okyanus payını tahmin eder; toplamın yaklaşık yarısı olan kara buzu doğrudan AR6'dandır. SSP3-7.0 eğitimde yoktu, değeri ara değerlemedir. Kara buzunun geçmişteki payı tek noktadan (Tuapse) alındı.

Analizler Claude desteğiyle hazırlanmıştır.
