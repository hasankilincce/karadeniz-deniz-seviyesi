# Karadeniz deniz seviyesi - kod paketi

Kurulum:  pip install xarray netCDF4 scipy pandas matplotlib torch
Girdi:    yeni_altimetri_verisi.nc  (degisken: sla; boyutlar: time, latitude, longitude)
          Asagidaki komutlarda --nc yerine dosyanizin adini yazin.

Calistirma sirasi
1. python 01_trend_map.py   --nc yeni_altimetri_verisi.nc --out out
     Hucre bazli trend haritasi (mm/yil), AR(1) duzeltmeli hata, anlamlilik noktalamasi, CSV.
2. python 02_regions.py     --nc yeni_altimetri_verisi.nc --out out
     Samsun/Trabzon/Sinop/Rize/Zonguldak + acik deniz bolgeleri; ciftler icin FARK SERISI testi.
     (Bolge tanimlari utils.py sonunda: POINTS, BOXES.)
3. python 03_baselines.py   --nc yeni_altimetri_verisi.nc
     Havza ortalamasi icin referans modeller (sureklilik, mevsimsel naif, trend+mevsim, AR2).
4. python 04_convlstm.py    --nc yeni_altimetri_verisi.nc --out out --epochs 40 --seeds 1 --final
     ConvLSTM, 1/3/6/12 ay: RMSE tablosu, beceri haritalari; --final: tum veriyle yeniden egit,
     Nisan 2026 sonrasi 1/3/6/12 ay tahmini. Once --epochs 2 ile deneyin. CPU'da saatler surer.
     Ciktilar: convlstm_rmse.csv, convlstm_cell_rmse.npz, convlstm_future_cells.npz, haritalar.
5. python 05_extrapolate.py --nc yeni_altimetri_verisi.nc --out out
     Yalnizca Karadeniz verisi: trend surerse 2030/2050/2100 (belirsizlik araligiyla).
6. python 06_figures_en.py  --nc yeni_altimetri_verisi.nc --out out
     Rapor icin Ingilizce sekiller (trend haritasi, bolgeler, projeksiyon).
7. python 07_convlstm_regions.py --nc yeni_altimetri_verisi.nc --npz out/convlstm_cell_rmse.npz --future out/convlstm_future_cells.npz --out out
     04 bittikten sonra: ConvLSTM bolge tablosu (Tablo 9), Ingilizce beceri haritasi (Sekil 18),
     bolgelere gore gelecek tahmini.

Opsiyonel: 05_scenarios.py kuresel deniz seviyesi (NASA) ve senaryo egrisi gerektirir; bu projede kullanilmadi.

Egitim/test ayrimi: trend+mevsim yalnizca <=2015 verisinden hesaplanir (veri sizintisi yok).
