# Modeller

Her model bir klasör, her klasörün **tek sahibi** var. Kim hangi modelde: [docs/MODEL_PLANI.md](../docs/MODEL_PLANI.md).

```text
models/<model>/
├── README.md          sahip, kaynak, ilk adımlar, sonuç tablosu
├── starter.ipynb      Colab başlangıç notebook'u (ortak kısımlar hazır, ⚠️ işaretli hücreler modele göre doldurulur)
└── results/
    └── <sahip>_<koşu>/metrics.json     her koşunun ölçümü (tahminler ve ağırlıklar Drive'da kalır)
```

Starter notebook'ların ortak kısımları (kurulum, örneklem, kesit/hacim hazırlama, hizalama, tahmin kaydı, ölçüm) sentetik veriyle uçtan uca test edildi. Modele özgü hücreler gerçek modelle çalıştırılmadı: resmî depoya göre doğrulanmalı.

Yeni model: `_sablon/` klasörünü kopyala.
