# Sonuç Tablosu

Bu dosya `python scripts/update_leaderboard.py` ile üretilir; elle düzenleme. Yalnızca **aynı örneklemdeki** sonuçlar birbiriyle karşılaştırılabilir. Ölçü: kapalı etiket doğruluğu, `differential_reasoning` hariç (bkz. docs/DENEY_PROTOKOLU.md). Taban: her soru türü için train'deki en sık etiket.

## test_mini_100 (test, 617 soru) · taban mikro 0.5397 / makro 0.5196

| # | Model | Sahip | Koşu | Makro | Mikro | Tabanı geçti mi (makro) | Ayrıştırılamayan | Tarih |
|---:|---|---|---|---:|---:|---|---:|---|
| 1 | qwen38_radiology | ibrahim | [base_testmini](../models/qwen38_radiology/results/ibrahim_base_testmini/metrics.json) | 0.607 | 0.655 | ✅ | 0.3% | 2026-12-11 |
| 2 | autorg_brain | ibrahim | [report_testmini](../models/autorg_brain/results/ibrahim_report_testmini/metrics.json) | 0.396 | 0.441 | — | 0.0% | 2026-12-05 |

## test_pilot_50 (test, 289 soru) · taban mikro 0.5606 / makro 0.5236

| # | Model | Sahip | Koşu | Makro | Mikro | Tabanı geçti mi (makro) | Ayrıştırılamayan | Tarih |
|---:|---|---|---|---:|---:|---|---:|---|
| 1 | lingshu | yusuf_demiray | [lora_Lingshu-7B_4bit_align1_trainhard_train_pilot_150_2ep_lr0.0001_testpilot](../models/lingshu/results/yusuf_demiray_lora_Lingshu-7B_4bit_align1_trainhard_train_pilot_150_2ep_lr0.0001_testpilot/metrics.json) | 0.690 | 0.713 | ✅ | 0.0% | 2026-12-15 |
| 2 | qwen3vl_lora | baha | [lora150_testpilot](../models/qwen3vl_lora/results/baha_lora150_testpilot/metrics.json) | 0.689 | 0.727 | ✅ | 0.0% | 2026-11-19 |
| 3 | qwen3vl_lora | baha | [zeroshot_testpilot](../models/qwen3vl_lora/results/baha_zeroshot_testpilot/metrics.json) | 0.654 | 0.657 | ✅ | 0.0% | 2026-11-18 |
| 4 | qwen38_radiology | ibrahim | [base_testpilot](../models/qwen38_radiology/results/ibrahim_base_testpilot/metrics.json) | 0.585 | 0.654 | ✅ | 0.0% | 2026-12-11 |
| 5 | lingshu | yusuf_demiray | [zeroshot_Lingshu-7B_4bit_align1_testpilot](../models/lingshu/results/yusuf_demiray_zeroshot_Lingshu-7B_4bit_align1_testpilot/metrics.json) | 0.579 | 0.585 | ✅ | 0.0% | 2026-12-14 |

## val_mini_50 (val, 294 soru) · taban mikro 0.5544 / makro 0.5347

| # | Model | Sahip | Koşu | Makro | Mikro | Tabanı geçti mi (makro) | Ayrıştırılamayan | Tarih |
|---:|---|---|---|---:|---:|---|---:|---|
| 1 | qwen38_radiology | ibrahim | [base_valmini](../models/qwen38_radiology/results/ibrahim_base_valmini/metrics.json) | 0.668 | 0.673 | ✅ | 0.7% | 2026-12-11 |
| 2 | qwen38_radiology | ibrahim | [lora_valmini](../models/qwen38_radiology/results/ibrahim_lora_valmini/metrics.json) | 0.632 | 0.656 | ✅ | 0.7% | 2026-12-11 |
| 3 | qwen38_radiology | ibrahim | [noimg_valmini](../models/qwen38_radiology/results/ibrahim_noimg_valmini/metrics.json) | 0.618 | 0.612 | ✅ | 0.7% | 2026-12-11 |
| 4 | autorg_brain | ibrahim | [report_valmini](../models/autorg_brain/results/ibrahim_report_valmini/metrics.json) | 0.459 | 0.459 | — | 0.0% | 2026-12-04 |
