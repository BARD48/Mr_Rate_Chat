# Veri Kaynakları ve Verinin Ayrıntılı Açıklaması

Bu belge projede kullanılan bütün veri kaynaklarını, bağlantılarını ve soru-cevap setine giden yolu ayrıntılı anlatır. Setin günlük kullanımı (dosyalar, alanlar, değerlendirme) için kısa rehber: [VERI_YONERGESI.md](VERI_YONERGESI.md).

> Bu repoda **veri yok**. Soru-cevap dosyaları, raporlar ve MR görüntüleri yalnızca ekibin özel Google Drive klasöründe duruyor (lisans: bkz. 10. bölüm).

---

## 1. Kısa özet: veri hangi katmanlardan geçti?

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

---

## 2. Bağlantılar

### 2.1. Ana veri kaynağı

| Kaynak | Bağlantı | Ne var | Erişim |
|---|---|---|---|
| **MR-RATE** (ana depo) | https://huggingface.co/datasets/Forithmus/MR-RATE | Native-space NIfTI beyin ve omurga MR hacimleri, radyoloji raporları, metadata, split ve etiket dosyaları | Hugging Face'te kullanım koşullarını kabul etmek gerekir; akademik/ticari olmayan lisans |
| Kullandığımız sabit sürüm | revision `f6e39794e7820c96c18465231a30da424e6d1c69` | Aktarım ve rapor envanteri bu sürüme göre | — |
| MR-RATE türev depoları | Ana veri kartından bağlantılı: `MR-RATE-coreg`, `MR-RATE-atlas`, `MR-RATE-nvseg-ctmr` | Aynı inceleme içinde T1'e rijit hizalanmış (coreg), MNI şablonuna hizalanmış (atlas) ve segmentasyon türevleri | **Bizde yok**: Drive'a yalnızca ana depodaki native-space görüntüler aktarıldı |

### 2.2. Ekibin Drive klasörleri (özel; erişim için Baha'dan paylaşım iste)

Her klasörün ve dosyanın tek tek bağlantısı (28 batch klasörü dahil): [DRIVE_LINKLERI.md](DRIVE_LINKLERI.md).

| Klasör | Drive yolu | İçerik |
|---|---|---|
| Zorlaştırılmış set | `Bitirme Projesi/zorlastirilmis_set_20830/` ([klasör](https://drive.google.com/drive/folders/1wkTcIwDAVZKq8HPlcUlzj3fPQ1a09iom)) | `qa_train.jsonl.gz`, `qa_val.jsonl`, `qa_test.jsonl`, `final_metrics.json`, `degerlendir.py`, `VERI_YONERGESI.md` |
| MR arşivleri | `Bitirme Projesi/data/Mr-Rate/MR-RATE_Longitudinal_8374/mri_sade/batch00 … batch27/` | Her inceleme için bir `<study_uid>_mri_only.zip` (23.176 arşiv) |
| Ortak önbellek | `Bitirme Projesi/mrvqa_cache/` | Notebook'ların çıkardığı kesitler, hizalı hacimler, çalışma klasörleri (ilk çalıştırmada oluşur) |
| Deney çıktıları | `Bitirme Projesi/mrvqa_runs/<model>/<sahip>_<koşu>/` | `predictions.jsonl`, `metrics.json`, `config.json`, checkpoint'ler |

Paylaşılan klasörü kendi Drive'ında görmek için: Drive → "Benimle paylaşılanlar" → klasöre sağ tık → "Kısayol ekle" → "Drive'ım". Kısayolu `Bitirme Projesi` adıyla eklersen notebook'lardaki varsayılan yollar değişmeden çalışır.

### 2.3. Dış değerlendirme ve karşılaştırma için ilgili veri setleri

| Veri seti | Bağlantı | Ne işe yarar | Dikkat |
|---|---|---|---|
| **BrainTRACE** | https://huggingface.co/datasets/lanqz7766/BrainTRACE | MR-RATE'ten türetilmiş boylamsal klinik akıl yürütme soruları (yalnızca test; görüntü ve rapor içermez) | **Hasta örtüşmesi var**: hastalarının bir kısmı bizim train setimizde. Dış test olarak kullanılırsa örtüşen hastaları train'den çıkar ya da yalnızca bizim val/test hastalarıyla örtüşen kısmı kullan. Asla eğitimde kullanma. |
| **LUMIERE** | https://doi.org/10.1038/s41597-022-01881-7 · [Figshare](https://figshare.com/collections/The_LUMIERE_Dataset_Longitudinal_Glioblastoma_MRI_with_Expert_RANO_Evaluation/5904905) | 91 glioblastoma hastası, 638 inceleme; T1, T1c, T2, FLAIR + otomatik segmentasyon + uzman RANO | Serbest metin rapor yok; ölçüm/progresyon deneyleri için |
| **Time-Aware Multi-View MRI** | https://github.com/wafaAlghallabi/Time-Aware-MRI | 890 hasta, 3.920 uzman doğrulamalı boylamsal soru-cevap; 16 VLM karşılaştırması | Değişim yönü ve yerleşim için bağımsız test |

Modellerin bağlantıları: [MODEL_PLANI.md](MODEL_PLANI.md). Literatür: [literatur/](literatur/).

---

## 3. Katman 1: MR-RATE kaynak verisi

| Birim | Sayı |
|---|---:|
| Metadata dosyası (batch) | 28 (`batch00`–`batch27`) |
| Seri düzeyinde metadata satırı | 705.254 |
| Hasta (`patient_uid`) | 83.425 |
| İnceleme (`study_uid`) | 98.334 |

**Her inceleme için:**
- **Görüntüler:** NIfTI MR serileri, native space; yeniden örnekleme veya hizalama yok.
- **Rapor:** 5 metin alanı.
  - `report`: tam metin
  - `clinical_information`: klinik istem
  - `technique`: sekans ve kontrast
  - `findings`: bulgular
  - `impression`: sonuç
- **Kaynak etiketleri:** 37 sınıflı (`mrrate_labels.csv`) ve 74 sınıflı (`mrrate_neurovfm74_labels.csv`) çoklu 0/1 etiketler. Bu etiketler kaynak etiketleyicinin çıktısı; histopatolojik doğrulama değil.
- **Split:** Kaynağın kendi train/val/test ayrımı (`splits.csv`). Yeni split oluşturmadık.

Bizim setteki sorular ve cevaplar İngilizce; kaynak rapor metinleri MR-RATE'in verdiği haliyle, değiştirilmeden kullanıldı.

---

## 4. Katman 2: Boylamsal alt küme (`MR-RATE_Longitudinal_8374`)

### 4.1. Seçim kuralı

1. İncelemenin hasta kimliği tekil olmalı.
2. İncelemenin tek ve geçerli bir anonim tarihi (`anon_study_date`, ISO biçiminde) olmalı.
3. Hastanın **en az iki farklı tarihte** incelemesi olmalı. Aynı gündeki iki inceleme tarih sayısını artırmaz.
4. Metadata'da cinsiyet alanı kendi içinde çelişen 5 hastanın bütün incelemeleri dışlandı.

| | İlk seçim | Dışlanan | **Aktif kohort** |
|---|---:|---:|---:|
| Hasta | 8.379 | 5 | **8.374** |
| İnceleme / arşiv | 23.192 | 16 | **23.176** |
| MR serisi | 190.089 | 155 | **189.934** |

### 4.2. Zaman ekseni

| Ölçü | Değer |
|---|---|
| Hasta başına farklı tarih | 2–41 (5.820 hastada 2, 1.282 hastada 3, 501 hastada 4 …) |
| İlk–son tarih farkı | en az 1, **medyan 526**, en çok 3.276 gün |
| Ardışık iki tarih arası | en az 1, **medyan 211,5**, en çok 3.262 gün |
| Anonim tarih aralığı | 2016-01-24 – 2026-12-19 |

Tarihler anonimleştirilmiş. Aralıkların gerçek klinik aralıkları birebir koruduğu bağımsız olarak belgelenmedi. Bu yüzden "6 haftada yanıt" gibi kesin zaman eşiklerine dayanmayın.

### 4.3. Split dağılımı (kaynaktan)

| Split | İnceleme | Hasta |
|---|---:|---:|
| train | 21.521 | 7.750 |
| val | 597 | 247 |
| test | 926 | 370 |
| split bilgisi yok | 132 | 7 |

Birden fazla split'e yayılan hasta yok. Aynı hastanın bütün zaman noktaları ve çiftleri aynı split'te kalır.

### 4.4. MR serileri

| Sekans (`classified_modality`) | Seri | En az iki tarihte bu sekansı olan hasta |
|---|---:|---:|
| T1w | 83.232 | 8.374 |
| FLAIR | 45.841 | 7.721 |
| T2w | 40.879 | 8.169 |
| SWI | 19.929 | 5.513 |
| MRA | 53 | 5 |

- **DWI/ADC yok.** Kaynak arşivlerde ve metadata'da difüzyon serisi bulunmuyor. Difüzyona dayanan sorular setten çıkarıldı.
- **Kontrast:** T1w sayısı kontrastlı T1 sayısı değil. Pratikte `t1w-*-2` adlı seriler kontrast sonrası; DICOM'da bunu gösteren güvenilir bir alan yok.
- **Seri adı:** `<sekans>-raw-<düzlem>[-N]`, örneğin `flair-raw-axi`, `t2w-raw-cor`, `t1w-raw-sag-2`, `swi-raw-axi`.
  - Düzlemler: `axi` (eksenel), `cor` (koronal), `sag` (sagittal), `obl` (oblik).
  - Bizim sette 40 farklı seri adı geçiyor.
- **Protokol farkı:** Bütün incelemelerde aynı seriler, aynı düzlem ya da aynı kesit kalınlığı yok.
  - T2 ve bazı SWI serileri kalın kesitli 2B çekimler.
  - Eksenel FLAIR ve kontrastlı T1'in bir kısmı yaklaşık 1 mm'lik 3B çekimler.
  - Bazı seriler 4B; notebook ilk hacmi kullanıyor.

### 4.5. Arşiv yapısı ve boyut

```text
mri_sade/batchNN/<study_uid>_mri_only.zip
└── <study_uid>/img/<study_uid>_<seri>.nii.gz      (ya da .nii)
```

- **Boyut:** 23.176 arşiv, doğrulanmış toplam 2.616.772.366.204 bayt (≈ 2,6 TB).
- **Arşivde olmayanlar:** Kaynak ZIP'lerdeki `seg/` klasörü (beyin ve yüz silme maskeleri) MR-only pakete alınmadı. Bu yüzden beyin maskesi yok.
- **Bütünlük:** Paketleme sırasında görüntüler yeniden örneklenmedi, hizalanmadı, normalize edilmedi; dosyalar bayt düzeyinde korundu. Her üye SHA256 ve CRC ile doğrulandı.
- **Drive'dan okuma yavaş olabilir.** Notebook'lar arşivden yalnızca gereken seriyi okur ve sonucu önbelleğe yazar.

### 4.6. Raporların durumu

| Durum | İnceleme |
|---|---:|
| Kaynak rapor satırı yok | 39 |
| Satır var, beş alan da boş | 47 |
| En az bir alan dolu | 23.090 |
| Metin analizine uygun | **23.088** |

Boş alan sayıları (rapor satırı olan 23.137 incelemede):

| Alan | Boş |
|---|---:|
| `clinical_information` | 9.828 |
| `impression` | 1.844 |
| `technique` | 311 |
| `findings` | 93 |

---

## 5. Katman 3: Boylamsal rapor çiftleri

Her hasta için tarihler sıralanır ve ardışık iki tarih bir çift olur (önceki → güncel).

- **Aynı gün birden fazla inceleme:** O gün atlanır ve onun üzerinden köprü kurulmaz. Hangisinin "önceki" olduğu tahmin edilmez.
- **Uygunluk:** İki ucunda da kullanılabilir rapor olan çiftler tutulur.

| Aşama | Çift |
|---|---:|
| Teorik ardışık aralık (23.142 tarih noktası − 8.374 hasta) | 14.768 |
| Aynı gün belirsizlikleri çıkarıldıktan sonra | 14.731 |
| İki raporu da uygun (**kullanılabilir çift**) | **14.650** |

**Bir çiftin taşıdığı bilgi:** Aynı hastanın iki raporu, aradaki gün sayısı ve raporlarda yazan değişimler.

**Taşımadığı bilgi:**
- Lezyonun görüntüde birebir izlendiği.
- İki hacmin hizalı olduğu.
- RANO gibi resmi bir yanıt değerlendirmesi.

**Önemli tuzak:** Güncel raporun "önceki tetkikle karşılaştırıldığında" dediği tetkik her zaman çiftin önceki çalışması olmuyor. Bazen arada başka bir tetkik var. Bu yüzden her soruda `comparison_anchor` alanı tutuluyor (bkz. [VERI_YONERGESI.md](VERI_YONERGESI.md)).

---

## 6. Katman 4: Soru-cevap üretimi ve denetim

### 6.1. Nasıl yazıldı?

1. **Çift paketi:** Her çift için iki raporun bölümleri, aradaki gün sayısı, iki çalışmanın seri listesi ve Drive arşiv yolları tek bir pakette toplandı.
2. **Yazım:** Bir dil modeli bu paketten nöroradyoloğun soracağı türden sorular yazdı. Her soruda kapalı bir etiket ve raporlardan kelimesi kelimesine alıntılar (`evidence`) var.
3. **Kör denetim:** İkinci bir model, yazım kurallarını görmeden, her soru-cevabı iki rapora karşı denetledi. Kararlar: `supported` (dayanıyor), `partly` (kısmen) ya da `unsupported` (dayanmıyor).
4. **Ayıklama:** Yalnızca `supported` olanlar ve difüzyon gerektirmeyenler son sete girdi.

Kullanılan modeller Claude ailesindendir. İlk üretimde bir model yazdı, daha güçlü bir model denetledi. Zorlaştırılmış sette val/test yeniden yazımı ve denetimi oturum içinde, train'in yeni kısmı API ile yapıldı.

### 6.2. Üretim setleri

| Set | Çift | Sonuç |
|---|---:|---|
| Val/test üretimi | 902 (val ve test çiftlerinin tamamı) | 6.391 geçerli soru-cevap; %93,9 "dayanıyor" |
| Train üretimi | 4.200 (13.705 train çiftinden; API kredisi bitince durdu) | 25.200 denetlenmiş soru-cevap |

### 6.3. Zorlaştırma (sıkı kurallar, "hard profile")

İlk set fazla genel bulundu: cevapların yarısı "stabil" ya da "hayır" idi. Kurallar sıkılaştırıldı:

- **Kapalı etiket:** Her soru türünün sabit etiket listesi var.
- **Sekans:** Her soruda bakılacak MR sekansı belirtiliyor.
- **Ölçüm eşiği:** Ölçüm varsa değişim etiketi %20 eşiğine göre veriliyor ve ölçümler mm olarak yazılıyor.
- **Konum:** Taraf ve bölge ayrı alanlarda.
- **Çeldirici sorular:** Çiftte başka bir değişiklik varken var olmayan bir bulguyu soran sorular eklendi.
- **Yalnızca bu çiftin karşılaştırması:** Raporun başka bir tetkikle karşılaştırdığı ya da yalnızca genel özet yapan sorular çıkarıldı.

Setin `final_metrics.json` dosyasındaki türetme zinciri:

| Adım | Soru-cevap |
|---|---:|
| Kaynak: denetimde "dayanıyor" bulunan üretim setleri | 31.031 |
| 1. Yalnızca çiftin önceki çalışmasıyla karşılaştıranlar | 20.284 |
| 2. Genel özet soruları çıkarıldı | 18.159 |
| 3. Etiketi kapalı sınıfa indirilebilenler | 15.293 |
| 4. 2.352 çift yeni kurallarla yazıldı (val/test'in tamamı, train'in bir kısmı) | 26.123 |
| 5. Train'de "değişiklik yok" cevapları %40'a indirildi | **20.830** |

| Ölçü | Kaynak setler | Zorlaştırılmış set |
|---|---:|---:|
| Farklı cevap etiketi | 4.495 | 30 |
| "Stabil / hayır" cevabı | %52,9 | %45,5 |
| Sekans belirtilen soru | %34,2 | %100 |
| Çiftin kendi önceki çalışmasıyla karşılaştıran | %65,4 | %89,1 |

Yeniden yazılan test ve val çiftlerinde denetimden geçme oranı test için %98,2, val için %96,9.

---

## 7. Katman 5: Zorlaştırılmış set (çalıştığımız veri)

| | Train | Val | Test | Toplam |
|---|---:|---:|---:|---:|
| Soru-cevap | 15.413 | 2.042 | 3.375 | 20.830 |
| Çift | 4.710 | 347 | 555 | 5.612 |
| Hasta | 3.513 | 243 | 365 | 4.121 |

**Kaynak:**
- Test (3.375) ve val (2.042): Tamamı sıkı kurallarla yeniden yazıldı ve yeniden denetlendi.
- Train: 6.585 kayıt sıkı kurallarla yazıldı; 8.828 kayıt ilk üretim setinden kurallarla dönüştürüldü (`answer_label_original` alanı bunlarda var).

**Sekans dağılımı:**

| Sekans | Soru |
|---|---:|
| T1c | 5.653 |
| FLAIR | 5.119 |
| T2 | 5.073 |
| Birden fazla sekans | 3.472 |
| SWI | 1.143 |
| T1pre | 370 |

**Sekansın kaynağı:** 3.116 soruda raporda yazıyor, 5.712 soruda kuraldan geliyor, 12.002 soruda yazan model seçti.

**Diğer özellikler:**
- Çeldirici: 1.789 soru.
- `certainty` (kesinlik): 13.879 soruda raporda açıkça yazıyor (`explicit`), 6.951 soruda iki rapordan çıkarıldı (`inferred`).
- `comparison_anchor`: 18.554 soruda çiftin önceki çalışması, 2.140 soruda belirsiz, 136 soruda başka bir tetkik.
- İki çekim arası medyan süre: 178 gün.

Soru türleri, etiketler, alanlar ve değerlendirme kuralı: [VERI_YONERGESI.md](VERI_YONERGESI.md).

---

## 8. Görüntülerle çalışırken bilinmesi gerekenler

- **Hizalama yok.** Önceki ve güncel çekim hasta uzayında. Bir test çiftinde kafa 36 mm kaymış ve 8° dönmüştü.
  - `mrvqa.MRIPreparer(align=True)` (notebook'larda `ExperimentConfig(align=True)`) önceki hacmi güncel hacme rijit (6 serbestlik derecesi) hizalıyor ve iki çekimden aynı fiziksel düzlemleri kesiyor.
  - Hizalama kalite kontrolünden geçmezse o seri hizalamasız kesitlere dönüyor.
  - Gerekçe ve literatür: [literatur/](literatur/).
- **Yön:** Kesitler kanonik RAS'a çevrilip radyolojik düzende gösteriliyor (hastanın sağı görüntünün solunda). Sağ/sol sorularında (`lesion_location`) bu önemli.
- **Eksik seri.** `relevant_series` bir çalışmada yoksa aynı sekans ve düzleme, o da yoksa aynı sekansa geçiliyor.
- **Maske yok.** Beyin maskesi ve lezyon segmentasyonu arşivlerde yok. Gerekirse ayrıca üretilmeli (ör. SynthStrip, tümör segmentasyon modeli).

---

## 9. Kimlikler

| Kimlik | Örnek biçim | Anlamı |
|---|---|---|
| `patient_uid` | sayı (metin olarak tut) | Anonim hasta |
| `study_uid` | 10 karakter, büyük harf ve rakam | Anonim inceleme; arşiv adı da bu |
| `case_id` | `<patient_uid>_<önceki study_uid>_<güncel study_uid>` | Çalışma çifti |
| `qa_id` | `<case_id>_qNN` | Tek soru-cevap |
| `series` | `flair-raw-axi` | İnceleme içindeki seri |

---

## 10. Lisans ve kullanım koşulları

- MR-RATE **CC BY-NC-SA** lisanslı: ticari olmayan kullanım, kaynak göstererek, türevler aynı lisansla. Bizim soru-cevap setimiz raporlardan türetildiği için aynı koşullara tabi.
- Soru-cevaplar, rapor alıntıları ve görüntüler **herkese açık bir yere** yüklenmez: GitHub (bu repo dahil), Hugging Face, Kaggle, herkese açık Drive bağlantısı olmaz.
- Eğitilen model ağırlıkları ve adaptörler de kendi Drive'ımızda kalır.
- Harici bir API'ye (kapalı model) veri göndermeden önce MR-RATE kullanım koşullarını kontrol edip ekiple konuşun.
- Tezde ve yayında MR-RATE'e atıf yapılır.

---

## 11. Kısa sözlük

| Terim | Anlamı |
|---|---|
| Native space | Görüntünün çekildiği haliyle koordinat sistemi; başka bir görüntüye ya da şablona hizalanmamış |
| Rijit hizalama | Yalnızca döndürme ve kaydırma (6 serbestlik derecesi); aynı hastanın iki çekimi için standart |
| Çift (pair) | Aynı hastanın önceki ve güncel incelemesi |
| Çeldirici (distractor) | Çiftte başka bir değişiklik varken, var olmayan bir bulguyu soran soru |
| Kapalı etiket | Soru türüne ait sabit cevap listesinden biri (ör. `increased`, `left`) |
| En sık etiket tabanı | Her soru türü için train'deki en sık etiketi tahmin etmek; modelin geçmesi gereken alt sınır |
| Mikro / makro doğruluk | Bütün sorular üzerinden doğruluk / soru türlerinin doğruluk ortalaması |
