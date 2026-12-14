# Mr_Rate_Chat · Boylamsal Beyin MR Soru-Cevap

[![CI](https://github.com/BARD48/Mr_Rate_Chat/actions/workflows/ci.yml/badge.svg)](https://github.com/BARD48/Mr_Rate_Chat/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![Kod stili: ruff](https://img.shields.io/badge/kod%20stili-ruff-261230)
![Veri lisansı](https://img.shields.io/badge/veri-CC%20BY--NC--SA-lightgrey)

**CMP 491 bitirme projesi.** Aynı hastanın iki beyin MR çekimine (önceki → güncel) bakıp bir nöroradyoloğun soracağı soruları cevaplayan modeller geliştiriyor ve karşılaştırıyoruz. Bütün modeller **aynı soruları, aynı görüntü hazırlığını ve aynı ölçüyü** kullanır; sonuçlar tek bir tabloda karşılaştırılır.

> "Lezyon büyüdü mü?" · "Yeni kontrastlanan lezyon var mı?" · "Rezeksiyon sonrası rezidü var mı?" · "Lezyon hangi tarafta?"

## İçindekiler

- [Proje](#proje)
- [Veri](#veri)
- [Yöntem: üç yol](#yöntem-üç-yol)
- [Değerlendirme](#değerlendirme)
- [Ekip ve modeller](#ekip-ve-modeller)
- [Durum](#durum)
- [Repo düzeni](#repo-düzeni)
- [Başlamak](#başlamak)
- [Katkı akışı](#katkı-akışı)
- [Veri, lisans ve gizlilik](#veri-lisans-ve-gizlilik)
- [Belgeler](#belgeler)

## Proje

Beyin MR takibinde soru çoğu zaman tek bir çekimde ne görüldüğü değil, iki çekim arasında ne değiştiğidir: lezyon büyüdü mü, yeni bir bulgu var mı, ameliyattan sonra rezidü kaldı mı. Bu projede görüntü-dil modellerinin bu soruları **iki çalışmayı karşılaştırarak** cevaplayıp cevaplayamadığını ölçüyoruz.

**Görev.** Girdi: aynı hastanın önceki ve güncel MR çalışması ile İngilizce bir soru. Çıktı: sorunun türüne ait kapalı etiketlerden biri (ör. `increased`, `no_residual`) ve bir iki cümlelik açıklama.

**Amaçlar.**

1. En sık etiket tabanını açıkça geçen ve iki çekim arasındaki değişimi gerçekten görüntüden çıkaran bir model geliştirmek.
2. [Literatür taramamızdaki](docs/literatur/Longitudinal_MRI_LLM_Akademik_Model_Inceleme_2026.pdf) modelleri aynı veri, aynı örneklem ve aynı ölçüyle karşılaştırmak.

"Gerçekten görüntüden" vurgusunun sebebi tabanın yüksek olması: her soru türünde en sık etiketi söyleyen bir tahminci, görüntüye hiç bakmadan test setinde 0,572 doğruluk alıyor. Bu yüzden her sonuç tabanla birlikte raporlanıyor ve sette **1.789 çeldirici soru** var (çiftte başka bir şey değişmiş, ama soru var olmayan bir bulguyu soruyor).

## Veri

Soru-cevap setini [MR-RATE](https://huggingface.co/datasets/Forithmus/MR-RATE) veri setinden türettik: en az iki farklı tarihte incelemesi olan hastaların ardışık çalışma çiftleri ve bu çiftlerin radyoloji raporları.

```text
MR-RATE (Hugging Face, Forithmus/MR-RATE)
  83.425 hasta · 98.334 inceleme · beyin ve omurga MR + radyoloji raporları
        │  en az iki farklı tarihte incelemesi olan hastalar
        ▼
Boylamsal alt küme (MR-RATE_Longitudinal_8374)
  8.374 hasta · 23.176 inceleme · 189.934 MR serisi · ~2,6 TB (Drive)
        │  aynı hastanın ardışık iki incelemesi, iki raporu da kullanılabilir
        ▼
Boylamsal rapor çiftleri
  14.650 çift (önceki → güncel)
        │  raporlardan soru-cevap yazımı + kör model denetimi
        ▼
Üretim setleri (val/test 902 çift, train 4.200 çift)
  denetimden geçen 31.031 soru-cevap
        │  sıkı kurallar: kapalı etiket, sekans, çeldirici; val/test ve train'in bir kısmı yeniden yazıldı
        ▼
Zorlaştırılmış set (zorlastirilmis_set_20830)   ← modelleri bununla eğitip ölçüyoruz
  20.830 soru-cevap · 5.612 çift · 4.121 hasta
```

| | Train | Val | Test | Toplam |
|---|---:|---:|---:|---:|
| Soru-cevap | 15.413 | 2.042 | 3.375 | **20.830** |
| Çalışma çifti | 4.710 | 347 | 555 | 5.612 |
| Hasta | 3.513 | 243 | 365 | 4.121 |

- **Hasta sızıntısı yok:** bölümler arasında ortak hasta bulunmuyor; bölümler MR-RATE'in kendi train/val/test ayrımından geliyor.
- **12 soru türü:** lezyonun yeri, yeni bulgu, stabilite, aralık değişimi, kontrastlanma, rezolüsyon, komplikasyon, cerrahi durum, ölçüm değişimi, tedavi yanıtı, genel özet ve ayırıcı akıl yürütme. Her türün kapalı bir etiket listesi var.
- **Cevaplar raporlardan geliyor:** soru-cevaplar görüntüden değil, iki çalışmanın radyoloji raporlarından yazıldı. Her cevabı ikinci bir model iki rapora karşı kör olarak denetledi; sette yalnızca "rapora dayanıyor" onayı alanlar var.
- **Sınır:** etiketleri uzman radyolog görüntü üzerinde doğrulamadı. Model "raporda yazanı görüntüden çıkarmayı" öğreniyor.
- **Veri bu repoda değil:** soru-cevaplar, raporlar ve MR görüntüleri ekibin özel Drive klasöründe ([Veri, lisans ve gizlilik](#veri-lisans-ve-gizlilik)).

Ayrıntı: [docs/VERI_YONERGESI.md](docs/VERI_YONERGESI.md) (alanlar, etiketler, bilinen sınırlar) · [docs/VERI_KAYNAKLARI.md](docs/VERI_KAYNAKLARI.md) (setin nasıl türetildiği).

## Yöntem: üç yol

Modelleri üç yoldan deniyoruz. Hepsinde görüntü hazırlığı (önceki çekimi güncel çekime rijit hizalama, kesit ya da hacim çıkarma), istem ve ölçüm ortaktır; değişen yalnızca modeldir.

```mermaid
flowchart LR
    P["Önceki çalışma<br/>MR arşivi"] --> PREP
    C["Güncel çalışma<br/>MR arşivi"] --> PREP
    PREP["MRIPreparer<br/>rijit hizalama · kesit · hacim"]
    Q["Soru + izinli etiketler"]
    PREP --> Y1["1. yol · VQAModel<br/>görüntü + soru → cevap"]
    PREP --> Y2["2. yol · StudyReportModel / PairReportModel<br/>çalışma ya da çift raporu"]
    PREP --> Y3["3. yol · MeasurementModel<br/>segmentasyon + ölçüm → rapor"]
    Q --> Y1
    Y2 --> A["Ortak cevaplayıcı<br/>TextAnswerer · Qwen3-8B"]
    Y3 --> A
    Q --> A
    Y1 --> L["Label: etiket"]
    A --> L
    L --> E["Run + evaluate<br/>mikro / makro doğruluk + taban"]
```

| Yol | Ne yapar | Temel sınıf | Modeller |
|---|---|---|---|
| 1. Doğrudan soru-cevap | Görüntüler + soru → etiket | `VQAModel` | Qwen3-VL, MedGemma, M3D-LaMed |
| 2. Rapor → cevap | Model rapor yazar → ortak cevaplayıcı rapordan cevaplar | `StudyReportModel`, `PairReportModel` | NeuroVFM-LLM, AutoRG-Brain, BrainDiff, PIRTA, Brainfound |
| 3. Ölçüm → rapor → cevap | Segmentasyon ve ölçümden rapor | `MeasurementModel` | BTReport |

2. ve 3. yolda bütün modeller **aynı cevaplayıcıyı** kullanır; böylece fark rapor üreten modelden gelir.

2. yol modelleri soruyu görmeden rapor yazdığı için soru-cevapta dezavantajlıdır. Bu beklenen bir sonuç ve tezde tartışılacak bir karşılaştırma.

Ortak kodun veri akışı, sınıfları ve bir modeli bağlama örneği: [docs/MIMARI.md](docs/MIMARI.md).

## Değerlendirme

- **Ölçü:** kapalı etiket doğruluğu. İki sayı raporlanır: mikro (bütün sorular) ve makro (soru türü ortalaması). `differential_reasoning` soruları açık uçlu olduğu için ölçüme girmez; eksik tahmin yanlış sayılır.
- **Taban:** her soru türü için train'deki en sık etiket. Test setinde mikro **0,572**, makro **0,533**; standart küçük testte (`test_mini_100`) mikro **0,540**, makro **0,520**. Bir modelin işe yaradığını söylemek için bu tabanı geçmesi gerekir.
- **Makro neden önemli:** türler dengesiz. `stability` neredeyse hep `stable` (taban 0,997); `surgical_status` 9 etiketli ve en zor tür (taban 0,037).
- **Test'e dokunma:** ayarlar val'de (`val_mini_50`) seçilir; test yalnızca son ayarla bir kez çalıştırılır.
- **Aynı örneklem:** yalnızca aynı örneklemdeki sonuçlar birbiriyle karşılaştırılır; standart örneklemler `samples/` altında.

Ayrıntı: [docs/DENEY_PROTOKOLU.md](docs/DENEY_PROTOKOLU.md) · Sonuçlar: [results/LEADERBOARD.md](results/LEADERBOARD.md)

## Ekip ve modeller

| Model | Klasör | Yol | Sahip |
|---|---|---|---|
| Qwen3-VL-8B + LoRA (referans pilot) | [`models/qwen3vl_lora`](models/qwen3vl_lora) | 1 | Baha |
| MedGemma 1.5 4B | [`models/medgemma_1_5`](models/medgemma_1_5) | 1 | İbrahim |
| NeuroVFM-LLM | [`models/neurovfm_llm`](models/neurovfm_llm) | 2 | Murat |
| AutoRG-Brain | [`models/autorg_brain`](models/autorg_brain) | 2 | Muhammed |
| BrainDiff | [`models/braindiff`](models/braindiff) | 2 | Yusuf Demiray |
| Lingshu-7B + LoRA | [`models/lingshu`](models/lingshu) | 1 | Yusuf Demiray |
| M3D-LaMed · PIRTA · Brainfound · BTReport | `models/…` | 1 · 2 · 2 · 3 | boşta |

Güncel dağıtım ve durum: [docs/MODEL_PLANI.md](docs/MODEL_PLANI.md).

## Durum

Kasım 2026 itibarıyla:

- **Veri seti hazır:** 20.830 soru-cevap (sürüm 18 Kasım 2026).
- **Ortak altyapı hazır:** `mrvqa` 0.2.0. Sentetik veriyle uçtan uca testleri var; gerçek veri ve GPU gerektirmez.
- **Model notebook'ları hazır, modeller sırada:** 9 modelin başlangıç notebook'u ve Qwen3-VL pilotu ortak kodu kullanıyor. Starter'lardaki modele özgü sınıflar henüz gerçek modellerle çalıştırılmadı.
- **İlk sonuçlar var:** Qwen3-VL-8B pilotu `test_pilot_50` örnekleminde (289 soru) tabanı geçti. Sıfır atış: mikro 0,657, makro 0,654. LoRA (150 train çifti): mikro 0,727, makro 0,689. Taban: mikro 0,561, makro 0,524. Örneklem küçük; ayrıntı [pilot raporunda](models/qwen3vl_lora/Qwen3-VL_pilot_sonuc_raporu.pdf), tablo [results/LEADERBOARD.md](results/LEADERBOARD.md).
- **Diğer modellerde henüz koşu yok.**

Plan: hazırlık → modeli çalıştırma → sıfır atış ölçüm → ince ayar (LoRA) → test setinde son ölçüm → hata analizi. Aşamalar ve model başına güncel durum: [docs/MODEL_PLANI.md](docs/MODEL_PLANI.md).

## Repo düzeni

Repo üç şeyi birbirinden ayırır: herkesin kullandığı ortak kod ve kurallar (`mrvqa/`, `samples/`, `docs/`, `tests/`), her biri tek kişiye ait model klasörleri (`models/<model>/`) ve repoya hiç girmeyen veri (Drive).

```text
Mr_Rate_Chat/
├── mrvqa/                       ortak kod (pip install -e .)
│   ├── config.py                 ExperimentConfig: bütün ayarlar tek yerde
│   ├── experiment.py             Experiment: örneklem → görüntü → tahmin → Run → metrics.json
│   ├── models/                   model sözleşmesi (VQAModel, ReportModel, ...) ve kayıt (register)
│   ├── imaging/                  seri eşleme, zip okuma, rijit hizalama, kesit, önbellek düzeni
│   ├── prompts.py                PromptBuilder: ortak istem ve cevap ayrıştırma
│   ├── data.py · sampling.py     kayıtlar, izinli etiketler, örneklemler
│   ├── runs.py · evaluate.py     tahmin kaydı ve ortak ölçü (komut satırı: mrvqa-evaluate)
│   ├── answerer.py               2. ve 3. yolun ortak metin cevaplayıcısı
│   ├── leaderboard.py            results/LEADERBOARD.md üretimi
│   └── mri.py · _compat.py       eski adlar (uyumluluk, DeprecationWarning)
├── models/<model>/              her model bir klasör, her klasörün bir sahibi
│   ├── README.md · starter.ipynb
│   └── results/<sahip>_<koşu>/metrics.json
├── notebooks/00_ortak_hazirlik.ipynb   örneklem + kesit/hacim önbelleği (CPU), hizalama QC
├── samples/                     standart örneklemler (yalnızca çift kimlikleri)
├── results/LEADERBOARD.md       bütün sonuçların ortak tablosu (betikle üretilir)
├── docs/                        mimari, veri yönergesi, protokol, model planı, Drive bağlantıları, literatür
├── tests/                       pytest; sentetik veri ve sahte modellerle uçtan uca
├── .github/                     CI, PR ve issue şablonları, CODEOWNERS
├── pyproject.toml               paket, bağımlılıklar, ruff ve pytest ayarları
└── .pre-commit-config.yaml      ruff, nbstripout, veri dosyası engeli
```

## Başlamak

### Colab'da (deneyler)

1. **Belgeleri oku:** [docs/VERI_YONERGESI.md](docs/VERI_YONERGESI.md) (set, etiketler, değerlendirme) ve [docs/DENEY_PROTOKOLU.md](docs/DENEY_PROTOKOLU.md) (kurallar, örneklemler, koşu adları).
2. **Modelini al:** [docs/MODEL_PLANI.md](docs/MODEL_PLANI.md) tablosunda adının yanındaki model senin. Boşta olanı almak için önce tabloya adını yaz.
3. **Colab'ı bir kez kur:** Secrets'a `GH_TOKEN` (bu repo, *Contents: Read-only*) ve gerekiyorsa `HF_TOKEN` ekle; paylaşılan `Bitirme Projesi` klasörünü Drive'ına kısayol olarak ekle ([protokol, 7. bölüm](docs/DENEY_PROTOKOLU.md#7-colab-kurulumu-bir-kez)).
4. **Notebook'u çalıştır:** `models/<model>/starter.ipynb`. Ayarlar tek hücrede (`ExperimentConfig`); modele özgü tek yer ⚠️ işaretli model sınıfı. Kesitleri GPU harcamadan önce [notebooks/00_ortak_hazirlik.ipynb](notebooks/00_ortak_hazirlik.ipynb) ile CPU'da hazırlayabilirsin.
5. **Sonucu ekle:** `metrics.json` → `models/<model>/results/<sahip>_<koşu>/`, sonra `python scripts/update_leaderboard.py` ve PR ([CONTRIBUTING.md](CONTRIBUTING.md)).

### Yerelde (ortak kod geliştirme)

```bash
git clone https://github.com/BARD48/Mr_Rate_Chat.git && cd Mr_Rate_Chat
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # mrvqa paketi + pytest, ruff, pre-commit
pre-commit install               # commit öncesi: ruff, notebook çıktısı temizliği, veri dosyası engeli
pytest                           # sentetik veriyle; gerçek veri ve GPU gerekmez
```

## Katkı akışı

Herkes kendi dalında çalışır, `main`e PR ile girilir; CI (ruff, notebook temizliği, testler) yeşil olmalı ve kod sahibi onaylamalı. Ayrıntı: [CONTRIBUTING.md](CONTRIBUTING.md).

## Veri, lisans ve gizlilik

- **MR-RATE CC BY-NC-SA lisanslı:** ticari olmayan kullanım, kaynak göstererek, türevler aynı lisansla. Soru-cevap setimiz raporlardan türetildiği için aynı koşullara tabi.
- **Repoya girmeyenler:** soru-cevaplar, rapor alıntıları, MR görüntüleri, kesitler, tahminler ve eğitilmiş ağırlıklar. `pre-commit` bunları engeller; notebook çıktıları commit'te otomatik temizlenir.
- **Atıf:** Tezde ve yayında MR-RATE'e atıf yapılır: [Forithmus/MR-RATE](https://huggingface.co/datasets/Forithmus/MR-RATE) (makale atfı için veri kartındaki BibTeX kullanılır). Ayrıntı: [docs/VERI_KAYNAKLARI.md](docs/VERI_KAYNAKLARI.md#10-lisans-ve-kullanım-koşulları).
- **Kodun lisansı:** henüz belirlenmedi (ekip kararı).

## Belgeler

| Belge | İçerik |
|---|---|
| [docs/VERI_YONERGESI.md](docs/VERI_YONERGESI.md) | Set, alanlar, etiketler, değerlendirme kuralı |
| [docs/VERI_KAYNAKLARI.md](docs/VERI_KAYNAKLARI.md) | Verinin kaynağı ve ayrıntılı açıklaması |
| [docs/DRIVE_LINKLERI.md](docs/DRIVE_LINKLERI.md) | Drive'daki klasör ve dosyaların bağlantıları |
| [docs/MIMARI.md](docs/MIMARI.md) | Ortak kodun veri akışı, sınıfları ve bir modeli bağlama örneği |
| [docs/DENEY_PROTOKOLU.md](docs/DENEY_PROTOKOLU.md) | Kurallar, örneklemler, koşu adları, Colab kurulumu |
| [docs/MODEL_PLANI.md](docs/MODEL_PLANI.md) | Hangi model kimde, üç yol, aşamalar |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Geliştirme ortamı, dal/commit/PR akışı, yeni model ekleme |
| [CHANGELOG.md](CHANGELOG.md) | Ortak koddaki değişiklikler |
