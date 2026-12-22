# Çalışma düzeni

1. `main` dalından kısa ve açıklayıcı adlı bir dal açın: `sst-trend-analizi`, `convlstm-erken-durdurma` gibi.
2. Göndermeden önce şunları çalıştırın:

   ```bash
   ruff check .
   ruff format .
   pytest
   ```

   Testler gerçek veriye ihtiyaç duymaz.
3. Pull request açın, ne değiştiğini ve sonuçları etkileyip etkilemediğini yazın. Kontroller geçince ve bir ekip arkadaşı bakınca birleştirin.

## Kurallar

- **Veri dosyası eklemeyin.** Yeni bir veri kullanıyorsanız kaynağını, dönemini ve birimini `data/README.md` dosyasına yazın.
- **Kişisel bilgi eklemeyin:** öğrenci numarası, telefon, e-posta, sohbet kaydı.
- `results/` içindeki bir sonuç değişiyorsa README'deki sayıları da güncelleyin.
- Denemeler için `--out outputs/...` kullanın, bu klasör depoya girmez.
- Birden fazla betikte gereken kodu `src/karadeniz/` altına koyun.
