# Örneklemler

Her örneklem iki dosya: `<ad>.txt` (her satırda bir çift kimliği, `case_id`) ve `<ad>.json` (nasıl seçildiği). Dosyalarda soru, cevap ya da rapor metni yok.

| Örneklem | Bölüm | Çift | Ne için |
|---|---|---:|---|
| `val_mini_50` | val | 50 | İstem ve ayar denemeleri |
| `test_pilot_50` | test | 50 | Qwen pilotunun test çiftleri |
| `test_mini_100` | test | 100 | Standart küçük test (tabakalı: her soru türünden) |
| `train_pilot_150` | train | 150 | Küçük ince ayar denemeleri |

Kendi örneklemini notebook'ta `exp.make_sample('<adin>_<aciklama>_<n>', n_pairs=..., ...)` ile kur (buraya kaydeder; işlev olarak `mrvqa.sampling.make_sample` / `save_sample`) ve commit et. Var olan örneklem dosyaları değiştirilmez. Ayrıntı: [docs/DENEY_PROTOKOLU.md](../docs/DENEY_PROTOKOLU.md).
