# Boylamsal Beyin MR Soru-Cevap Seti: Kullanım Yönergesi

**Set:** `zorlastirilmis_set_20830` · **Sürüm:** 18 Kasım 2026 · **Kaynak veri:** MR-RATE (boylamsal alt küme)

Bu belge, sette kendi modelini deneyecek ekip üyeleri için yazıldı. Verinin nereden geldiği ve bütün bağlantılar: [VERI_KAYNAKLARI.md](VERI_KAYNAKLARI.md). Sonuçların birbiriyle karşılaştırılabilmesi için **5. bölümdeki değerlendirme kuralına** herkesin uyması gerekiyor.

---

## 1. Set ne içeriyor?

Aynı hastanın iki MR çalışması (önceki → güncel) için nöroradyoloğun soracağı türden sorular ve cevaplar. Örnekler:

- "Tümör alındı mı?"
- "Lezyon büyüdü mü?"
- "Yeni kontrastlanan lezyon var mı?"
- "Lezyon hangi tarafta?"

| | Train | Val | Test | Toplam |
|---|---:|---:|---:|---:|
| Soru-cevap | 15.413 | 2.042 | 3.375 | **20.830** |
| Çalışma çifti | 4.710 | 347 | 555 | 5.612 |
| Hasta | 3.513 | 243 | 365 | 4.121 |

- **Hasta sızıntısı yok:** Bölümler arasında ortak hasta bulunmuyor. Bölümler MR-RATE'in kendi train/val/test ayrımından geliyor.
- **Çift başına soru:** Ortalama 6 soru.
- **Aralık:** İki çekim arasındaki medyan süre 178 gün.

### Cevaplar nereden geliyor?

Cevaplar **görüntüden değil, iki çalışmanın radyoloji raporlarından** yazıldı. Her cevap ikinci bir model tarafından iki rapora karşı kör olarak denetlendi; sette yalnızca **"rapora dayanıyor"** onayı alanlar var.

- **Test ve val:** Tamamı sıkı kurallarla yeniden yazıldı ve yeniden denetlendi. Denetimden geçme oranı test için %98,2, val için %96,9 oldu.
- **Train:** 6.585 kayıt aynı sıkı kurallarla yazıldı; 8.828 kayıt önceki denetimli setten kurallarla dönüştürüldü.

> **Önemli:** Etiketler uzman radyolog tarafından görüntü üzerinde doğrulanmadı. Model "raporda yazanı görüntüden çıkarmayı" öğreniyor. Raporda geçmeyen bir bulguyu görüntüde gören model, bu sette yanlış sayılabilir.

---

## 2. Dosyalar

Drive: `Bitirme Projesi/zorlastirilmis_set_20830/` (yerelde aynı klasör adı)

| Dosya | İçerik |
|---|---|
| `qa_train.jsonl.gz` | Train (Drive'da 10 MB sınırı yüzünden sıkıştırılmış; `gzip.open(..., 'rt')` ile okunur) |
| `qa_val.jsonl` | Val: model seçimi ve ayar denemeleri için |
| `qa_test.jsonl` | Test: **yalnızca son ölçüm için** |
| `final_metrics.json` | Setin nasıl türetildiğine dair sayılar |
| `degerlendir.py` | Ortak değerlendirme betiğinin tek dosyalık kopyası; repoda aynısı `python -m mrvqa.evaluate` (5. bölüm) |
| `hard_set_analizi.html` | Setin önceki sürüme göre analizi (Türkçe) |

MR görüntüleri ayrı bir yerde duruyor: `Bitirme Projesi/data/Mr-Rate/MR-RATE_Longitudinal_8374/` (bkz. 4. bölüm).

```python
import json, gzip
def oku(yol):
    ac = gzip.open if yol.endswith('.gz') else open
    with ac(yol, 'rt', encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]
train = oku('qa_train.jsonl.gz'); val = oku('qa_val.jsonl'); test = oku('qa_test.jsonl')
```

---

## 3. Kayıt yapısı

Her satır bir soru-cevap kaydı. Temsili örnek (gerçek bir hastaya ait değil; alanlar gerçek kayıtlarla aynı):

```json
{
  "qa_id": "1234_AAAAAAAAAA_BBBBBBBBBB_q01",
  "case_id": "1234_AAAAAAAAAA_BBBBBBBBBB",
  "patient_uid": "1234", "split": "test",
  "prior_study_uid": "AAAAAAAAAA", "current_study_uid": "BBBBBBBBBB", "interval_days": 400,
  "question_type": "resolution",
  "question": "Are the white matter lesions seen on the previous examination still present?",
  "answer": "Yes, they persist. ... (temsili örnek, gerçek kayıt değil)",
  "answer_label": "persistent",
  "sequence_focus": "FLAIR", "requires_contrast": false, "distractor": false,
  "certainty": "inferred", "comparison_anchor": "pair_prior",
  "anatomy": ["periventricular_white_matter", "centrum_semiovale"],
  "evidence": [{"study": "prior", "section": "findings", "quote": "(rapordan kelimesi kelimesine alıntı)"}],
  "images": {"prior_archive": "mri_sade/batch05/AAAAAAAAAA_mri_only.zip",
             "current_archive": "mri_sade/batch07/BBBBBBBBBB_mri_only.zip",
             "relevant_series": ["flair-raw-sag"]},
  "audit": {"verdict": "supported", "note": "..."}
}
```

| Alan | Anlamı |
|---|---|
| `qa_id` | Benzersiz kimlik: `<case_id>_qNN`. Tahmin dosyasında bu kullanılır. |
| `case_id` | Çalışma çifti: `<hasta>_<önceki çalışma>_<güncel çalışma>` |
| `question`, `answer` | İngilizce soru ve açıklamalı cevap |
| `answer_label` | **Değerlendirmede kullanılan kapalı etiket** (6. bölümdeki listelerden biri) |
| `question_type` | 12 soru türünden biri |
| `sequence_focus` | Bakılması gereken sekans: `T1c`, `FLAIR`, `T2`, `SWI`, `T1pre` ya da `multiple` (birden fazla) |
| `requires_contrast` | Soru kontrastlı T1 gerektiriyor mu |
| `distractor` | `true` ise çeldirici soru: çiftte başka bir şey değişmiş ama soru, var olmayan bir bulguyu soruyor (1.789 kayıt) |
| `certainty` | `explicit`: raporda açıkça yazıyor; `inferred`: iki rapor karşılaştırılarak çıkarıldı |
| `comparison_anchor` | `pair_prior`: güncel rapor bu çiftin önceki çalışmasıyla karşılaştırıyor; `unclear` / `other_exam`: belirsiz ya da başka bir tetkikle karşılaştırıyor |
| `evidence` | Cevabı destekleyen, raporlardan kelimesi kelimesine alıntılar |
| `images.relevant_series` | Soruya en uygun seri adları |
| `measurement` | (352 kayıtta dolu) önceki ve güncel ölçüm (mm), % değişim |
| `location` | (`lesion_location` sorularında) taraf ve bölge |
| `sequence_source` | Sekansın kaynağı: raporda yazıyor (`report`), kuraldan (`rule`) ya da soruyu yazan modelden (`writer`) |

Bilinmeyen ek alanlar (ör. `answer_label_original`) çıkarılabilir; modele **girdi olarak verilmemeli.** `answer`, `evidence`, `audit` ve `measurement` cevabı içerdiği için girdiye kesinlikle eklenmemeli.

---

## 4. Görüntülere erişim

Her çalışma Drive'da bir zip arşivi:

```
<DATA_ROOT>/<images.prior_archive>      ör. .../MR-RATE_Longitudinal_8374/mri_sade/batch05/AAAAAAAAAA_mri_only.zip
  └── AAAAAAAAAA/img/AAAAAAAAAA_<seri>.nii.gz
```

- **Seri adları** `<sekans>-raw-<düzlem>[-N]` biçiminde: `flair-raw-axi`, `t2w-raw-axi`, `t1w-raw-axi-2`, `t1w-raw-sag-2`, `swi-raw-axi`... (toplam 40 farklı ad).
- **`t1w-*-2` serileri** pratikte kontrastlı T1. DICOM'da bunu gösteren bir alan yok.
- **DWI/ADC yok.** Arşivlerde difüzyon serisi bulunmuyor; difüzyona dayanan sorular setten çıkarıldı.
- **Görüntüler hasta uzayında (native space).** Önceki ve güncel çekim birbirine hizalı değil: kafa pozisyonu on milimetrelerce, açısı birkaç derece farklı olabiliyor (test ettiğimiz bir çiftte 36 mm ve 8°).
- **Eşleşen seri yoksa:** `relevant_series` bazen bir çalışmada bulunmayabilir. Aynı sekans ve düzlemdeki seriye, o da yoksa aynı sekansa geçin. Ortak koddaki `mrvqa.imaging.resolve()` bunu yapıyor.

**Hazır görüntü hattı:** `mrvqa.MRIPreparer` (notebook'larda `Experiment.prep`; bütün starter notebook'lar ve `models/qwen3vl_lora/pilot_colab.ipynb` bunu kullanır). Şunları yapıyor:

- **Rijit hizalama:** Önceki çekimi güncel çekime rijit olarak hizalıyor (SimpleITK, 6 serbestlik derecesi).
- **Kesitler:** Her iki çekimden aynı fiziksel düzlemlerden 5 kesit alıyor (seri başına, en fazla 2 seri, 384 px).
- **Yön:** Eksenel ve koronal kesitleri radyolojik düzende veriyor (hastanın sağı görüntünün solunda).
- **Kesitleri saklama:** Kesitleri Drive'daki ortak önbelleğe (`mrvqa_cache/`) kaydediyor; aynı ayarlarla çalışan başka modeller aynı kesitleri tekrar kullanır.

Farklı bir girdi tasarımı (3B hacim, farklı kesit sayısı, hizalamasız giriş) denenecekse, bunu sonuç raporunda açıkça yazın (7. bölüm).

---

## 5. Değerlendirme kuralı (herkes için aynı)

1. **Test'e dokunmayın.** Ayar, istem (prompt) ve epoch seçimi **val** üzerinde yapılır. Test yalnızca son modelle **bir kez** çalıştırılır.
2. **Ölçü `answer_label` doğruluğu.** Model, sorunun türüne ait etiketlerden birini üretmeli (6. bölüm). Notebook'taki istem şöyle: `Begin with 'Label: <label>' using one of the allowed labels, then give one or two sentences of explanation.`
3. **`differential_reasoning` soruları etiket doğruluğuna katılmaz.** Bu sorular açık uçlu, etiketleri `see_answer`. Test setinde 151 tane var; değerlendirmeye 3.224 soru giriyor.
4. **Ortak betik:** Notebook'lar bunu `Experiment.run` (içeride `mrvqa.runs.Run`) ile kendisi yapar. Elle ölçmek için tahminleri aşağıdaki biçimde yazın ve `python -m mrvqa.evaluate` (ya da Drive'daki `degerlendir.py`) ile ölçün:

   ```
   {"qa_id": "1234_AAAAAAAAAA_BBBBBBBBBB_q01", "pred_label": "persistent", "raw": "Label: persistent. The lesions ..."}
   ```
   ```bash
   python -m mrvqa.evaluate tahminler.jsonl --qa-dir <qa klasörü>                                   # test, tamamı
   python -m mrvqa.evaluate tahminler.jsonl --qa-dir <qa klasörü> --sample samples/test_mini_100.txt # standart küçük test
   python -m mrvqa.evaluate tahminler.jsonl --qa-dir <qa klasörü> --split val
   python -m mrvqa.evaluate --baseline --qa-dir <qa klasörü>                                         # en sık etiket tabanı
   ```

   - **Eksik tahmin:** Dosyada olmayan `qa_id` yanlış sayılır.
   - **Etiket karşılaştırması:** Etiket küçük harfe çevrilip birebir karşılaştırılır.
5. **İki sayı raporlanır:** genel doğruluk (mikro) ve soru türü ortalaması (makro). Makro önemli, çünkü bazı türler neredeyse tek etiketten oluşuyor (aşağıda).

### En sık etiket tabanı (her soru türü için train'de en sık görülen etiketi tahmin etmek)

| | Test | Val |
|---|---:|---:|
| Genel doğruluk (mikro) | **0,572** | 0,576 |
| Soru türü ortalaması (makro) | **0,533** | 0,527 |

Bir modelin işe yaradığını söyleyebilmek için **bu tabanı geçmesi** gerekir. Tür bazında test tabanı:

| Soru türü | n (test) | Taban | Not |
|---|---:|---:|---|
| stability | 636 | 0,997 | Neredeyse hep `stable`: bilgi taşımıyor, makroyu şişirir |
| new_finding | 544 | 0,610 | |
| lesion_location | 538 | 0,422 | Sağ/sol: görüntü yönüne dikkat |
| interval_change | 481 | 0,258 | |
| overall_summary | 330 | 0,630 | |
| enhancement_pattern | 189 | 0,471 | Kontrastlı T1 gerekir |
| complication | 138 | 0,674 | |
| surgical_status | 134 | 0,037 | 9 etiket; en zor tür |
| resolution | 126 | 0,468 | |
| measurement_change | 86 | 0,709 | |
| treatment_response | 22 | 0,591 | Az örnek; sonuç gürültülü |

---

## 6. Soru türleri ve izin verilen etiketler

Tüm setteki sayılar:

| Soru türü | Kayıt | Etiketler (sayı) |
|---|---:|---|
| `lesion_location` | 4.108 | left 1.535 · right 1.413 · bilateral 1.035 · midline 125 |
| `new_finding` | 3.987 | no 2.134 · yes 1.853 |
| `stability` | 3.785 | stable 3.765 · changed 20 |
| `interval_change` | 2.564 | unchanged 871 · increased 851 · decreased 774 · mixed 68 |
| `enhancement_pattern` | 1.307 | no_enhancement 658 · unchanged 294 · decreased 156 · new_enhancement 125 · increased 74 |
| `overall_summary` | 1.185 | stable 780 · progression 173 · mixed 117 · regression 115 |
| `differential_reasoning` | 872 | see_answer (açık uçlu, etiket doğruluğuna katılmaz) |
| `resolution` | 797 | resolved 565 · persistent 204 · partially_resolved 28 |
| `complication` | 668 | no 414 · yes 254 |
| `surgical_status` | 650 | residual_present 145 · no_residual 128 · extent_unclear 106 · gross_total_resection 70 · postoperative_change 69 · postoperative_no_recurrence_stated 65 · recurrence 33 · subtotal_resection 30 · not_operated 4 |
| `measurement_change` | 618 | unchanged 328 · decreased 166 · increased 120 · mixed 4 |
| `treatment_response` | 289 | regression 186 · complete_response 44 · stable 29 · mixed 19 · progression 11 |

- **Ölçüm etiketleri:** `measurement_change` ve `interval_change` etiketleri, ölçüm varsa **%20 eşiğine** göre verildi (±%20 içindeki değişim `unchanged`).
- **İstem için:** Modele verilen izin listesi o sorunun türüne ait etiketlerdir.

---

## 7. Sonuçları nasıl paylaşalım?

Ayrıntılı kural: [DENEY_PROTOKOLU.md](DENEY_PROTOKOLU.md). Özetle: `metrics.json` repoya (`models/<model>/results/<sahip>_<koşu>/`), tahmin dosyası Drive'a (`mrvqa_runs/`). Model klasöründeki README'ye her deneme için şu bilgileri yazın:

| Alan | Örnek |
|---|---|
| Model ve boyut | Qwen3-VL-8B-Instruct, 4-bit |
| Eğitim | LoRA r=16, 2 epoch, 150 çift (680 soru), `TRAIN_SOURCE=trainhard` |
| Görüntü girdisi | 2 seri × 5 kesit × 2 çalışma, 384 px, rijit hizalı, radyolojik düzen |
| Değerlendirilen bölüm | test (3.224 soru) |
| Mikro / makro doğruluk | 0,xxx / 0,xxx (taban 0,572 / 0,533) |
| Tür bazında tablo | `metrics.json` / `mrvqa.evaluate` çıktısı |
| Etiketi çıkarılamayan cevap oranı | % |
| Notlar | Zero-shot mu, ince ayarlı mı; GPU ve süre |

Zero-shot (eğitimsiz) sonucu da her zaman raporlayın; ince ayarın katkısı ancak böyle görülür.

---

## 8. Bilinen sınırlar

- **Etiketler rapordan geliyor.** Görüntüde görülmeyen bir şey raporda yazıyorsa model onu bilemez; tersi de geçerli.
- **Tek etikete yaslanan türler var.** `stability` neredeyse tümüyle `stable`; makro ortalamayı yorumlarken bunu hesaba katın.
- **Sekans bilgisinin bir kısmı tahmin.** `sequence_focus` değerlerinin 5.712'si kurala, 12.002'si soruyu yazan modele dayanıyor; yalnızca 3.116'sı raporda açıkça yazıyor.
- **Ölçüm alanı az.** `measurement` alanı yalnızca 352 kayıtta yapılandırılmış olarak var; diğer ölçüm soruları ölçümü cevap metninde veriyor.
- **Karşılaştırılan tetkik her zaman belli değil.** 2.140 kayıtta raporun hangi tetkikle karşılaştırdığı belirsiz (`comparison_anchor: unclear`).
- **BrainTRACE ile örtüşme var.** BrainTRACE (NeurIPS 2026, MR-RATE'ten türetilmiş açık test seti) hastalarının bir kısmı bizim train setimizde. BrainTRACE dış test olarak kullanılacaksa, örtüşen hastalar ya train'den çıkarılmalı ya da yalnızca bizim val/test hastalarıyla örtüşen kısmı kullanılmalı.

---

## 9. Lisans ve gizlilik

- **Lisans:** MR-RATE **CC BY-NC-SA** lisanslı: yalnızca ticari olmayan kullanım, kaynak gösterilerek. Bu set raporlardan türetildiği için aynı koşullara tabi.
- **Paylaşım:** Veriyi (soru-cevaplar, rapor alıntıları, görüntüler) GitHub, Hugging Face, Kaggle gibi **herkese açık yerlere yüklemeyin**; Drive klasörünü herkese açık bağlantıyla paylaşmayın.
- **Harici API'ler:** Kapalı bir modeli harici bir API ile denemeden önce, verinin o servise gönderilmesinin MR-RATE kullanım koşullarına uyduğunu kontrol edin ve ekiple konuşun.
- **Kaynak gösterme:** Tezde ya da makalede MR-RATE'e atıf yapılmalı.
