# Drive Bağlantıları: Verinin Drive'da Nerede Olduğu

Projenin bütün verisi Baha'nın Google Drive'ındaki **`Bitirme Projesi`** klasöründe. Bu belge her klasörün ve dosyanın bağlantısını, içeriğini ve hangi notebook'un onu kullandığını listeler. Verinin kendisinin ayrıntılı açıklaması: [VERI_KAYNAKLARI.md](VERI_KAYNAKLARI.md).

> **Erişim:** Bütün bağlantılar **özel**; yalnızca paylaşılan kişiler açabilir. Açamıyorsan Baha'dan `Bitirme Projesi` klasörünü seninle paylaşmasını iste. Bağlantıları herkese açık yapma ve repo dışına (mesajlaşma grupları, forumlar) kopyalama: MR-RATE lisansı (CC BY-NC-SA) yeniden dağıtımı sınırlar.
>
> Bağlantı listesi 18.11.2026'da Drive'dan alındı. Klasör taşınırsa bağlantı değişmez; silinip yeniden yüklenirse değişir.

---

## 1. Klasör ağacı

```text
Bitirme Projesi/                                   ← paylaşılan ana klasör
├── zorlastirilmis_set_20830/                      ← SORU-CEVAP SETİ (modeller bunu kullanır)
│   ├── qa_train.jsonl.gz
│   ├── qa_val.jsonl
│   ├── qa_test.jsonl
│   ├── final_metrics.json
│   └── hard_set_analizi.html
├── data/
│   ├── Mr-Rate/
│   │   └── MR-RATE_Longitudinal_8374/             ← MR GÖRÜNTÜLERİ VE RAPORLAR
│   │       ├── mri_sade/batch00 … batch27/        ← 23.176 MR arşivi (<study_uid>_mri_only.zip)
│   │       ├── mri/                               ← eski, yarım kalmış aktarım (KULLANMA)
│   │       ├── longitudinal_reports_8374_patients.csv
│   │       ├── MR_RATE_Longitudinal_Reports_8374.zip
│   │       ├── mri_transfer_manifest.csv
│   │       ├── mri_sade_transfer_status.json
│   │       └── mri_transfer_status.json
│   ├── 4D-Lung/                                   ← bu projeyle ilgisiz (akciğer verisi)
│   └── Longitudinal-CT/                           ← bu projeyle ilgisiz (BT verisi)
├── vqa_pilot/                                     ← eski Qwen3-VL pilotunun çıktıları (artık yazılmıyor; yeni koşular mrvqa_runs/qwen3vl_lora/)
├── mrvqa_cache/                                   ← (notebook'lar ilk çalıştırmada oluşturur) ortak kesit/hacim önbelleği
└── mrvqa_runs/                                    ← (notebook'lar ilk çalıştırmada oluşturur) deney çıktıları
```

**Colab'daki yollar** (Drive'ı `/content/drive` olarak bağladıktan sonra):

| Ne | Colab yolu | `mrvqa.paths.Paths` alanı |
|---|---|---|
| Ana klasör | `/content/drive/MyDrive/Bitirme Projesi` | `drive_root` |
| Soru-cevap seti | `.../Bitirme Projesi/zorlastirilmis_set_20830` | `qa_dir` |
| MR arşivleri | `.../Bitirme Projesi/data/Mr-Rate/MR-RATE_Longitudinal_8374` | `data_root` |
| Ortak önbellek | `.../Bitirme Projesi/mrvqa_cache` | `cache_dir` |
| Deney çıktıları | `.../Bitirme Projesi/mrvqa_runs` | `runs_dir` |

Paylaşılan klasörü kendi Drive'ında bu yolla görmek için: Drive → **Benimle paylaşılanlar** → `Bitirme Projesi` → sağ tık → **Düzenle → Kısayol ekle** → **Drive'ım**. Kısayol adı `Bitirme Projesi` kalırsa notebook'lardaki varsayılan yollar değişmeden çalışır. Farklı bir yere koyduysan notebook'ta `Paths(drive_root='/content/drive/MyDrive/<yol>')` yaz.

---

## 2. Ana klasör

| Klasör | Bağlantı | Açıklama |
|---|---|---|
| **Bitirme Projesi** | https://drive.google.com/drive/folders/1PcdYzUXXSb5hoKqj8szyWpb1UjcB4U2L | Paylaşılacak tek klasör; altındaki her şeye erişim verir |
| `data` | https://drive.google.com/drive/folders/1zxrLeCVU_UvJkWQ_BmuGOJj7BBKr0SdQ | Ham veri setleri |
| `vqa_pilot` | https://drive.google.com/drive/folders/1ebDRAmC7BQkarSW45zQl6tWFE8ZVuAbB | Pilotun **eski sürümünün** çıktıları: kesitler, hizalama günlüğü, değerlendirme cevapları, checkpoint ve adaptör. Pilot artık buraya yazmıyor: kesitler `mrvqa_cache/`, koşular `mrvqa_runs/qwen3vl_lora/` altında |
| `Veriler` (Google E-Tablo) | https://docs.google.com/spreadsheets/d/1EhMNztqcNENDaqJOGDtXIqRNXHN3kDC0-A1pP4Z39vw | Projenin başındaki veri seti listesi (bu belgede ayrıca açıklanmadı) |

---

## 3. Soru-cevap seti: `zorlastirilmis_set_20830`

Klasör: https://drive.google.com/drive/folders/1wkTcIwDAVZKq8HPlcUlzj3fPQ1a09iom

| Dosya | Bağlantı | Boyut | İçerik |
|---|---|---:|---|
| `qa_train.jsonl.gz` | https://drive.google.com/file/d/1W8JuCcwoqDWyFy5GEKsGD709c3TKtVFc | 3,5 MB (açılınca ~29 MB) | Train: 15.413 soru-cevap, 4.710 çift. Drive yükleme sınırı yüzünden gzip; `mrvqa.data.load_split` doğrudan okur |
| `qa_val.jsonl` | https://drive.google.com/file/d/1qtSG6FbRC3t9e2LLwhyqblNImihVe_n6 | 3,6 MB | Val: 2.042 soru-cevap, 347 çift. Ayar denemeleri için |
| `qa_test.jsonl` | https://drive.google.com/file/d/1Fu6iHxOkibuZLbzANn43zoPK6_eUKj0w | 6,0 MB | Test: 3.375 soru-cevap, 555 çift. Yalnızca son ölçüm için |
| `final_metrics.json` | https://drive.google.com/file/d/1-y0YiWRdRdZNf_-tR77FgXmKqZQFHS8t | 2 KB | Setin nasıl türetildiği: adım adım sayılar, önce/sonra ölçüler, sekans kaynakları |
| `hard_set_analizi.html` | https://drive.google.com/file/d/1Vq5C4NpVvdHUv4M4MN-LUIXPDS-SaMR- | 22 KB | Setin önceki sürüme göre analizi (Türkçe; tarayıcıda aç) |

Kayıt alanları, etiketler ve değerlendirme kuralı: [VERI_YONERGESI.md](VERI_YONERGESI.md).

---

## 4. MR görüntüleri ve raporlar: `MR-RATE_Longitudinal_8374`

| Klasör / dosya | Bağlantı | Açıklama |
|---|---|---|
| `Mr-Rate` | https://drive.google.com/drive/folders/1OpvGu9SEY3AE_7fGdXxsEURwJXFdOPXp | MR-RATE'e ait her şey |
| **`MR-RATE_Longitudinal_8374`** | https://drive.google.com/drive/folders/1xa7X6Senb7rguc_v9IBUzzf-_Gc8vua7 | Boylamsal alt küme: 8.374 hasta, 23.176 inceleme. Notebook'lardaki `data_root` |
| **`mri_sade`** | https://drive.google.com/drive/folders/16MBDi8KTpZM4-MMbXePRY37MqjPs3D5L | **Kullanılan MR arşivleri.** 28 batch klasöründe her inceleme için bir `<study_uid>_mri_only.zip`, toplam ≈ 2,6 TB. Soru-cevap kayıtlarındaki `images.prior_archive` / `images.current_archive` bu klasöre göre göreli yoldur (`mri_sade/batchNN/<study_uid>_mri_only.zip`) |
| `mri` | https://drive.google.com/drive/folders/1WG7FMvZPjuAeLs96YJsFhwRorYXLLDEY | **Kullanma.** İlk denenen, segmentasyon dosyalarını da içeren tam ZIP aktarımı; yarıda durduruldu, eksik. Yerine `mri_sade` kullanılıyor |
| `longitudinal_reports_8374_patients.csv` | https://drive.google.com/file/d/1gdfaHK1vMMo0Wm1ff6MYutVDhnlKy3Ul | 23.176 incelemenin radyoloji raporları: `report`, `clinical_information`, `technique`, `findings`, `impression`, tarih ve erişilebilirlik alanları (78 MB). Alanlar satır sonu içerebilir; standart bir CSV okuyucuyla oku |
| `MR_RATE_Longitudinal_Reports_8374.zip` | https://drive.google.com/file/d/19f0OX6gxo431uT0ZShNcpKCmcVqqjYav | Aynı raporların sıkıştırılmış paketi (9 MB) |
| `mri_transfer_manifest.csv` | https://drive.google.com/file/d/1X0vmG8yOrJDV3FajbqndPtnc5F_mPCL2 | Kaynak ZIP listesi: MR-RATE depo yolu, boyut, SHA256, revision |
| `mri_sade_transfer_status.json` | https://drive.google.com/file/d/1dKkLqKqkKNw1-rL45HLN6klt9a3gXBZD | `mri_sade` aktarımının tamamlanma durumu |
| `mri_transfer_status.json` | https://drive.google.com/file/d/1Xf_6V8UmTXvDPrKR8SGounhlk5VUzUmG | Eski `mri` aktarımının durumu (tarihsel) |

> **Raporlar hakkında:** Soru-cevap seti bu raporlardan yazıldı. Modele rapor metnini **girdi olarak vermek**, soruların cevabını vermek anlamına gelir; değerlendirmede bunu yapma. Raporlar yalnızca 2. yol modellerinin ürettiği raporları karşılaştırmak ya da hata analizi için kullanılabilir.

### 4.1. `mri_sade` batch klasörleri

Batch, MR-RATE'in veri dağıtım bölmesidir; hastalık grubu ya da train/test anlamı taşımaz. Bir hastanın incelemeleri farklı batch'lerde olabilir. Hangi arşivin hangi batch'te olduğunu kayıttaki `images.*_archive` yolu söyler.

| Batch | Bağlantı | Batch | Bağlantı |
|---|---|---|---|
| batch00 | https://drive.google.com/drive/folders/19dPEVkWMOM35eZI_IjPY89_v2w1rGGBg | batch14 | https://drive.google.com/drive/folders/1Ld7Dag42U_YyW-beRYzWGMxJbCSYbxAt |
| batch01 | https://drive.google.com/drive/folders/1PBdceJKG4VneKk8HGrggKQjuF3V-8Lw5 | batch15 | https://drive.google.com/drive/folders/17bjZwKlYJNVWUv4sJ8svz53cR7cARPL7 |
| batch02 | https://drive.google.com/drive/folders/1ui6uEOOmrCXgWiASaDzZU0UBnlWWMC2z | batch16 | https://drive.google.com/drive/folders/1Nv9p4zjVMv2IvhFJulnt8pxtuPPoA165 |
| batch03 | https://drive.google.com/drive/folders/1d1eLAveAzTjL6gd4mpXEnvun1VjNiZLk | batch17 | https://drive.google.com/drive/folders/1BPERU-mCxUC1Pjih-sSU-gc7xE5Gxq8w |
| batch04 | https://drive.google.com/drive/folders/1c0RG6321tBd8COf9nCKnJPKtIkSgIlwx | batch18 | https://drive.google.com/drive/folders/1i-fddHkFzTOPmEmM6i4Ckm2kAtklIHUe |
| batch05 | https://drive.google.com/drive/folders/1MOd0bTud_bjE1jnh3IJ_7StDQcpAtEwh | batch19 | https://drive.google.com/drive/folders/1goD-6t71YD9w4CQKoSaJ6f5qtdVUJTD9 |
| batch06 | https://drive.google.com/drive/folders/1bPuUr7skFiMZ5kRCPnCgrHY9Z9puH70v | batch20 | https://drive.google.com/drive/folders/1kvVoNT4BW7klFrTMJA5ebW5c2j4swCP9 |
| batch07 | https://drive.google.com/drive/folders/1CF3PJd9kCouU6wOmonMPPBucJgLn3OxD | batch21 | https://drive.google.com/drive/folders/1wmRvZ2BOnjt_SnplIXmgJ3mFJpo_vrEH |
| batch08 | https://drive.google.com/drive/folders/1wmv6PmDZFgoFden4tbNjKJXMcA3_ryCM | batch22 | https://drive.google.com/drive/folders/1RIcBlYBacYJ0ykRf36lWE39ig2vq2Gfe |
| batch09 | https://drive.google.com/drive/folders/1bSU9uPVSiEDobqwADkKm-z956y2Icmrn | batch23 | https://drive.google.com/drive/folders/1hU5NNvI1WgtzWK_8WMgCg4at8ZNbjHlx |
| batch10 | https://drive.google.com/drive/folders/1JqaNPd46wi9aiaVQrU6Ay9welEJ7vcoQ | batch24 | https://drive.google.com/drive/folders/1qLbGbLTbxFUMjNfx_q2Gza6hOAzqaF88 |
| batch11 | https://drive.google.com/drive/folders/1CyMtqbl1lleD-sqXg3CpozEjRDuDPElc | batch25 | https://drive.google.com/drive/folders/1_1DUYfTi8DpT8CxfRZw6XYptR66OPLj8 |
| batch12 | https://drive.google.com/drive/folders/1WvDs1YsPHEBfkZlnfWqpM78ETxmnZECZ | batch26 | https://drive.google.com/drive/folders/1RSy18hhFirTV272dRRs1B3ksGLmAIxqu |
| batch13 | https://drive.google.com/drive/folders/1xFV3Uf_bzoUwV0jdXnrCL9KQ6fKRx2Gh | batch27 | https://drive.google.com/drive/folders/1lTXnBmTE1RKNUTcX1kq7RG0IN7u7J0Dq |

### 4.2. Bir arşivin içi

```text
<study_uid>_mri_only.zip
└── <study_uid>/img/<study_uid>_<seri>.nii.gz      ör. flair-raw-axi, t2w-raw-axi, t1w-raw-sag-2
```

- **Arşivi elle bulmak:** `mri_sade/<batch>/` klasöründe dosya adını (`<study_uid>_mri_only.zip`) arat.
- **Drive dosya kimliği:** Soru-cevap kayıtlarında `images.prior_drive_file_id` ve `images.current_drive_file_id` alanlarında var. Bağlantıyı şöyle kurabilirsin: `https://drive.google.com/file/d/<id>`.
- **Okuma:** Notebook'lar arşivi indirmez. Drive'dan yalnızca gereken seriyi okur (`mrvqa.MRIPreparer`) ve sonucu `mrvqa_cache/` altına yazar.

---

## 5. Notebook'ların oluşturduğu klasörler

| Klasör | Ne zaman oluşur | İçerik | Silinirse |
|---|---|---|---|
| `mrvqa_cache/` | Bir starter ya da `00_ortak_hazirlik` notebook'u ilk çalıştığında | `slices_aligned_s5_px384/<case_id>/` hizalı kesitler ve QC bindirmeleri; `slices_s5_px384/<study_uid>/` hizalamasız kesitler; `volumes/<case_id>/` hizalı NIfTI hacimler; `studies/<study_uid>/` çalışma klasörleri; `align_log.jsonl` | Yeniden üretilir (zaman alır); veri kaybı olmaz |
| `mrvqa_runs/<model>/<sahip>_<koşu>/` | Bir model notebook'u tahmin yazmaya başladığında | `predictions.jsonl`, `config.json`, `metrics.json`, 2. yolda `generated_reports.json`; ince ayarda checkpoint ve adaptör | **Sonuçlar kaybolur**; silmeden önce `metrics.json`'ı repoya ekle |

Önbellek ortaktır: biri bir örneklemi hazırladıysa, aynı ayarlarla (`ExperimentConfig` içindeki `slices_per_series`, `img_size`) çalışan herkes kesitleri hazır bulur. Bunun için klasöre **düzenleme** yetkisi gerekir. Yalnızca görüntüleme yetkin varsa notebook'ta `Paths(cache_dir='/content/drive/MyDrive/<kendi klasörün>/mrvqa_cache')` yaz.

---

## 6. Drive dışındaki kaynaklar

| Kaynak | Bağlantı |
|---|---|
| MR-RATE (orijinal veri, Hugging Face) | https://huggingface.co/datasets/Forithmus/MR-RATE |
| Proje kodu (bu repo) | https://github.com/BARD48/Mr_Rate_Chat |
| Diğer veri setleri ve modeller | [VERI_KAYNAKLARI.md](VERI_KAYNAKLARI.md), [MODEL_PLANI.md](MODEL_PLANI.md) |
