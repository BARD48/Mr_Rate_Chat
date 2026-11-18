## Ne değişti?

<!-- Kısa özet. İlgili issue varsa: "Closes #12" -->

## Tür

- [ ] Model (`models/<model>/`)
- [ ] Sonuç (`metrics.json` + `results/LEADERBOARD.md`)
- [ ] Ortak kod (`mrvqa/`, herkesi etkiler)
- [ ] Belge / araç / CI

## Kontrol listesi

- [ ] Veri, kesit, tahmin (`predictions.jsonl`), rapor metni ya da model ağırlığı **yok** (pre-commit veri engeli geçti)
- [ ] Notebook çıktıları temiz
- [ ] `pytest` ve `pre-commit run --all-files` yerelde geçti
- [ ] Ayarlar val'de seçildi; test yalnızca son ayarla bir kez çalıştırıldı
- [ ] Sonuç ekliyorsam: `models/<model>/results/<sahip>_<koşu>/metrics.json`, `python scripts/update_leaderboard.py`, model README tablosu
- [ ] Ortak kodu değiştirdiysem: deneyin anlamı (istem, etiketler, ölçü, örneklemler, görüntü hazırlığı) korunuyor ya da değişiklik ekiple konuşuldu; eski adlar çalışıyor; testler ve CHANGELOG eklendi

## Sonuç (varsa)

| Örneklem | Sıfır atış / ince ayar | Girdi (seri × kesit, hizalı?, 2B/3B) | Makro | Mikro | Taban (makro / mikro) | Ayrıştırılamayan | GPU / süre |
|---|---|---|---:|---:|---|---:|---|
| | | | | | | | |

## Notlar

<!-- İnceleyenin bilmesi gerekenler: açık sorular, bilinen sınırlar -->
