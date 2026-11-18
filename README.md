# Mr_Rate_Chat: Boylamsal Beyin MR Soru-Cevap

Aynı hastanın iki beyin MR çekimine (önceki → güncel) bakıp nöroradyoloğun soracağı soruları cevaplayan bir model geliştiriyoruz. Örnek sorular:

- "Lezyon büyüdü mü?"
- "Yeni kontrastlanan lezyon var mı?"
- "Rezeksiyon sonrası rezidü var mı?"
- "Lezyon hangi tarafta?"

Veri: MR-RATE'ten türetilmiş **20.830 soru-cevap** (5.612 çalışma çifti, 4.121 hasta). Bu repo kodu, deney notebook'larını ve belgeleri içerir. **Veri burada değil**, ekibin özel Drive klasöründe (lisans).

## Hızlı başlangıç

1. **Belgeleri oku:**
   - [docs/VERI_YONERGESI.md](docs/VERI_YONERGESI.md): set, alanlar, etiketler, değerlendirme kuralı
   - [docs/VERI_KAYNAKLARI.md](docs/VERI_KAYNAKLARI.md): verinin kaynağı, bütün bağlantılar, ayrıntılı açıklama
   - [docs/DRIVE_LINKLERI.md](docs/DRIVE_LINKLERI.md): Drive'daki her klasörün ve dosyanın bağlantısı ve içeriği
   - [docs/DENEY_PROTOKOLU.md](docs/DENEY_PROTOKOLU.md): örneklemler, koşu adları, sonuç raporlama, git düzeni, Colab kurulumu
2. **Modelini al:** [docs/MODEL_PLANI.md](docs/MODEL_PLANI.md) tablosunda adının yanındaki modele bak. Bir model bir kişide; boşta olanı almak için önce tabloya adını yaz.
3. **Colab'ı kur (bir kez):** `GH_TOKEN` ve `HF_TOKEN` gizli anahtarlarını ekle, Drive kısayolunu bağla (bkz. protokol, 7. bölüm).
4. **Notebook'u çalıştır:** `models/<model>/starter.ipynb` dosyasını aç, `OWNER` alanına adını yaz, çalıştır. GPU harcamamak için kesitleri önce CPU'da [notebooks/00_ortak_hazirlik.ipynb](notebooks/00_ortak_hazirlik.ipynb) ile hazırlayabilirsin.
5. **Sonucu ekle:** `metrics.json` dosyasını `models/<model>/results/<adin>_<koşu>/` altına koy, `python scripts/update_leaderboard.py` çalıştır, PR aç.

## Klasör yapısı

```text
Mr_Rate_Chat/
├── README.md                    bu dosya
├── docs/
│   ├── VERI_YONERGESI.md         setin kullanımı: alanlar, etiketler, değerlendirme
│   ├── VERI_KAYNAKLARI.md        bütün veri bağlantıları ve verinin ayrıntılı açıklaması
│   ├── DRIVE_LINKLERI.md         Drive'daki klasör ve dosyaların bağlantıları
│   ├── DENEY_PROTOKOLU.md        kurallar, örneklemler, koşu adları, git ve Colab kurulumu
│   ├── MODEL_PLANI.md            hangi model kimde, üç yol, aşamalar
│   └── literatur/                model inceleme raporu ve hizalama literatürü (PDF)
├── mrvqa/                       ortak kod (bütün notebook'lar bunu kullanır)
│   ├── paths.py                  Drive yolları
│   ├── data.py                   kayıtları okuma, izinli etiketler, taban
│   ├── sampling.py               örneklem seçme / kaydetme
│   ├── mri.py                    kesit ve hacim hazırlama, rijit hizalama, önbellek
│   ├── prompts.py                ortak istem, cevaptan etiket ayrıştırma
│   ├── answerer.py               2. yol için ortak metin cevaplayıcı (Qwen3-8B)
│   ├── runs.py                   tahminleri kopmaya dayanıklı kaydetme, metrics.json
│   └── evaluate.py               ortak değerlendirme (komut satırı da var)
├── models/                      her model bir klasör, her klasörün bir sahibi
│   ├── _sablon/                  yeni model için kopyalanacak şablon
│   ├── qwen3vl_lora/             referans pilot (Baha)
│   ├── medgemma_1_5/             İbrahim
│   ├── neurovfm_llm/             Murat
│   ├── autorg_brain/             Muhammed
│   ├── braindiff/                Yusuf Demiray
│   └── m3d_lamed/ pirta/ brainfound/ btreport/   boşta
│       (her birinde: README.md, starter.ipynb, results/<sahip>_<koşu>/metrics.json)
├── notebooks/00_ortak_hazirlik.ipynb   örneklem + kesit/hacim önbelleği (CPU), hizalama QC
├── samples/                     standart örneklemler (yalnızca çift kimlikleri)
├── results/LEADERBOARD.md       bütün sonuçların ortak tablosu (betikle üretilir)
├── scripts/update_leaderboard.py
└── tests/                       ortak kodun testleri (sentetik veriyle)
```

## Üç yol

| Yol | Ne yapar | Modeller |
|---|---|---|
| 1. Doğrudan soru-cevap | Görüntüler + soru → etiket | Qwen3-VL, MedGemma, M3D-LaMed |
| 2. Rapor → cevap | Model rapor yazar → ortak cevaplayıcı rapordan cevaplar | NeuroVFM-LLM, AutoRG-Brain, BrainDiff, PIRTA, Brainfound |
| 3. Ölçüm → rapor → cevap | Segmentasyon ve ölçümden rapor | BTReport |

## Ölçü ve taban

Kapalı etiket doğruluğu: mikro (bütün sorular) ve makro (soru türü ortalaması). Her soru türü için en sık etiketi söyleyen taban, test setinde **0,572 / 0,533**; standart küçük testte (`test_mini_100`) **0,540 / 0,520**. Bir modelin işe yaradığını söylemek için bu tabanı geçmesi gerekir. Sonuçlar: [results/LEADERBOARD.md](results/LEADERBOARD.md).

## Ortak kodu yerelde test etmek

```bash
pip install -r requirements.txt
python -m unittest discover tests
```

## Lisans ve gizlilik

MR-RATE verisi CC BY-NC-SA. Soru-cevaplar, rapor alıntıları, MR görüntüleri, kesitler ve eğitilmiş ağırlıklar bu repoya ya da herkese açık bir yere **konmaz**. Notebook'ları commit etmeden önce çıktılarını temizle. Ayrıntı: [docs/VERI_KAYNAKLARI.md](docs/VERI_KAYNAKLARI.md#10-lisans-ve-kullanım-koşulları).
