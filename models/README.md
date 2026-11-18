# Modeller

Her model bir klasör, her klasörün **tek sahibi** var. Kim hangi modelde: [docs/MODEL_PLANI.md](../docs/MODEL_PLANI.md).

```text
models/<model>/
├── README.md          sahip, kaynak, ilk adımlar, sonuç tablosu
├── starter.ipynb      Colab başlangıç notebook'u (ortak kısımlar hazır; ⚠️ işaretli model sınıfı modele göre doldurulur)
└── results/
    └── <sahip>_<koşu>/metrics.json     her koşunun ölçümü (tahminler ve ağırlıklar Drive'da kalır)
```

Starter notebook'ların ortak kısımları (örneklem, kesit/hacim hazırlama, hizalama, tahmin kaydı, ölçüm) her CI koşusunda sentetik veriyle uçtan uca çalıştırılır (model hücresi sahte modelle değiştirilerek; `tests/test_notebooks.py`). Modele özgü sınıflar gerçek modelle çalıştırılmadı: resmî depoya göre doğrulanmalı. Model sınıfı sözleşmesi: [`mrvqa/models/base.py`](../mrvqa/models/base.py).

Yeni model: `_sablon/` klasörünü kopyala (adımlar: [CONTRIBUTING.md](../CONTRIBUTING.md#5-5-adımda-yeni-model)).
