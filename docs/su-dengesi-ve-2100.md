# Su dengesi, sterik etki ve 2100 tahmini

Havza ortalamasına Azak Denizi ve Marmara dahil değildir. Korelasyonlarda mevsim ve doğrusal trend çıkarılmıştır; aralıklar iki serinin otokorelasyonuna göre genişletilir.

## Su dengesi (`31_water_balance.py`)

Akılar BLKSEA_MULTIYEAR_PHY_007_004 reanalizinden gelir, 1993-01 - 2025-05. Açıklanan oran, 0-3 ay önceki akılarla, dörder yıllık dönemler sırayla dışarıda bırakılarak ölçülür: %50.

Su etkisi ayıklanmamış yıllık trend 2,45 ± 1,75 mm/yıl (1993-2024). Nehir ve yağış ayıklanınca 3,38 ± 1,07, buharlaşma da eklenince 2,91 ± 1,46. Aradaki fark hangi akıların seçildiğine bağlıdır, bu yüzden "yaklaşık 3 mm/yıl" denmelidir.

- Nehir girdisi reanalizin zorlamasıdır, istasyon ölçümü değildir. Tuna dışındaki nehirler yıldan yıla neredeyse hiç değişmez.
- Buharlaşmanın yıllık katsayısı fiziksel beklentinin tersine pozitiftir ve anlamlı değildir; ısınmayla birlikte arttığı için etkisi ayrılamıyor olabilir.
- Boğaz akışı modelde yoktur.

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

## Bir ay sonrası (`35_driver_forecast.py`)

AR(2) 5,11 cm; su akılarıyla 4,22; rüzgâr gerilmesiyle 4,10; ikisiyle 3,78 cm (test 2016-01 - 2025-05). ERA5 rüzgâr, basınç ve yağış kullanan modelin 3,33 cm'sini geçmez. 3 ay ve sonrasında kazanç gösterilemez.

Analizler Claude desteğiyle hazırlanmıştır.
