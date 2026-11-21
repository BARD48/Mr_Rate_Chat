# Deney Protokolü

Herkes aynı kurala uyarsa sonuçlar tek bir tabloda karşılaştırılabilir. Bu belge kuralları, örneklemleri, koşu adlandırmasını ve sonuçların nereye konacağını anlatır.

## 1. Altın kurallar

1. **Test'e dokunma.**
   - İstem, kesit sayısı, epoch gibi bütün ayarlar **val** ile seçilir (`val_mini_50` ya da val'in tamamı).
   - Test yalnızca son ayarla **bir kez** çalıştırılır.
   - Test sonucuna bakıp ayar değiştirdiysen bunu sonuç raporunda yaz.
2. **Eğitim yalnızca train ile yapılır.** Val ve test kayıtları eğitime, retrieval havuzuna ya da az atışlı (few-shot) örneklere girmez.
3. **Cevap içeren alanlar girdi olmaz.** `answer`, `answer_label`, `evidence`, `audit`, `measurement`, `location` modele verilmez (`mrvqa.data.model_input`).
4. **Ölçü ortak.**
   - Ölçüyü `mrvqa.evaluate` (notebook'larda `Experiment.run`) hesaplar.
   - Kapalı etiket doğruluğu mikro ve makro olarak raporlanır.
   - `differential_reasoning` hariç tutulur.
   - Eksik tahmin yanlış sayılır.
5. **Her sonuç tabanla birlikte verilir.** En sık etiket tabanı aynı örneklemde hesaplanır (`metrics.json` içinde var).
6. **BrainTRACE asla eğitimde kullanılmaz.** Dış test olarak kullanılacaksa hasta örtüşmesine dikkat (bkz. [VERI_KAYNAKLARI.md](VERI_KAYNAKLARI.md)).

## 2. Standart örneklemler (`samples/`)

Örneklemler çift düzeyinde: bir çiftin bütün soruları birlikte alınır. Dosyalarda yalnızca çift kimlikleri (`case_id`) var; içerik yok.

| Örneklem | Bölüm | Çift | Soru | Taban mikro / makro | Ne için |
|---|---|---:|---:|---|---|
| `val_mini_50` | val | 50 | 307 | 0,554 / 0,535 | İstem ve ayar denemeleri |
| `test_pilot_50` | test | 50 | 308 | 0,561 / 0,524 | Qwen pilotunun test çiftleri; hızlı karşılaştırma |
| `test_mini_100` | test | 100 | 647 | 0,540 / 0,520 | **Standart küçük test**: her soru türünden çift (tabakalı) |
| (tamamı) | test | 555 | 3.375 | 0,572 / 0,533 | Son ölçüm |
| (tamamı) | val | 347 | 2.042 | 0,576 / 0,527 | Ayrıntılı ayar |
| `train_pilot_150` | train | 150 | 694 | — | Küçük ince ayar denemeleri (Qwen pilotuyla aynı) |

- **Soru sayıları** `differential_reasoning` dahil. Ölçüme girenler biraz daha az; ör. test'in tamamında 3.224.
- **Tabanlar** her soru türü için train'deki en sık etiketi tahmin etmekle elde edildi.

### Kendi örneklemin

```python
# notebook'ta: samples/<ad>.txt ve .json dosyalarını yazar ve deneyi bu örneklemle sürdürür
exp.make_sample('<adin>_<aciklama>_<n>', n_pairs=100, seed=20261118, strategy='stratified',
                question_types=None, distractor=None, sequence_focus=['T1c'], min_interval_days=None,
                note='ne için seçtiğin')
```

Aynı işin işlev hâli: `mrvqa.sampling.make_sample(...)` ve `save_sample(...)`.

- **Ad biçimi:** `<adin>_<aciklama>_<n>`, ör. `murat_t1c_100` ya da `ibrahim_distractor_80`.
- **Repoya ekle:** Hem `.txt` hem `.json` dosyasını commit et ki başkaları aynı örneklemle karşılaştırabilsin.
- **Strateji:**
  - `random`: Çiftlerden rastgele seçer.
  - `stratified`: Az görülen soru türleri de örneklemde olsun diye her türden sırayla çift alır.
- **Filtreler** yalnızca uygun soruları içeren çiftleri bırakır: soru türü, çeldirici, sekans, en az aralık.

## 3. Görüntü ayarları

| Ayar | Varsayılan | Not |
|---|---|---|
| `align` | `True` | Önceki çekim güncel çekime rijit hizalanır; QC geçmezse hizalamasız |
| `slices_per_series` | 5 | Seri başına kesit (önceki ve güncel için ayrı ayrı) |
| `max_series` | 2 | Soru başına en fazla seri (`relevant_series` sırasıyla) |
| `img_size` | 384 | Kare PNG; 32'nin katı |
| `series_mode` | `'question'` | `'question'`: soruya göre seçilen seriler. `'five'`: her soruda beş sekansın tamamı (aşağıya bak) |

Hepsi `ExperimentConfig` alanıdır (notebook'ta ayar hücresi).

### Beş sekans modu (`series_mode='five'`)

Her soruda, soru hangi sekansla ilgili olursa olsun aynı beş sekans verilir: kontrastsız T1, kontrastlı T1, T2, FLAIR, SWI. Hekim de karşılaştırmayı bütün sekanslara bakarak yapar; bu mod `relevant_series` alanına (yani rapordan gelen ipucuna) dayanmaz.

- **Seri seçimi** (`mrvqa.imaging.series.resolve_standard`): sekans başına tek seri; düzlem önceliği eksenel, koronal, sagittal. T1'de eksiz seri (`t1w-raw-axi`) kontrastsız, `-2` (yoksa `-3`) ekli seri kontrastlı sayılır. Bu bir adlandırma kuralıdır, DICOM'dan doğrulanmış değildir.
- **Eksik sekans:** Bir sekans iki çalışmadan birinde yoksa o sekans verilmez, başka sekansla doldurulmaz; istemde `Not available in one or both studies: ...` satırıyla belirtilir.
- **`max_series` kullanılmaz.** Soru başına görüntü = 5 sekans × 2 çalışma × `slices_per_series`.
- **Kesit sayısı GPU'ya göre seçilir:** `mrvqa.five_sequence_budget(gpu_gb)` öneri verir.

| GPU belleği | Örnek | `slices_per_series` | Soru başına en çok görüntü | Yaklaşık görüntü jetonu (Qwen3-VL, 384 px) |
|---|---|---|---|---|
| < 20 GB | T4 | 2 | 20 | 3.300 |
| 20–39 GB | L4 | 3 | 30 | 5.000 |
| ≥ 39 GB | A100 | 5 | 50 | 8.300 |

Jeton sayıları Qwen3-VL içindir; başka modelde görüntü başına jeton farklıdır, kesit sayısını kendi modelinin bağlam uzunluğuna göre seç ve sonuç raporunda yaz. Hacim alan (3B) modeller bu ayardan etkilenmez; onlar için beş sekansı `export_study` ile çıkar.

Koşu adında modu belirt (ör. `zeroshot_five_valmini`); `run.json`'da `series_mode` alanı yalnızca `'five'` iken yazılır, eski koşuların kaydı değişmez. İki modun sonuçları ayrı satırlarda raporlanır, birbirine karıştırılmaz.

### Eksik sekans ve gereken sekans (beş sekans modunun ekleri)

Üçü de isteğe bağlıdır ve yalnızca `series_mode='five'` ile çalışır.

| Ne | Nasıl açılır | Ne yapar |
|---|---|---|
| Gereken sekansı söyleme | `ExperimentConfig(key_sequences=True)` | İstem modelden etiketin ardından `Key sequences: FLAIR, post-contrast T1` gibi bir satır ister. Eğitim hedefine bu satır kayıttaki `sequence_focus` alanından yazılır; gereken sekans verilmemişse `(not available)` eklenir. Etiket ayrıştırması ve ana ölçü değişmez. |
| Sekans düşürme (eğitim) | `mrvqa.imaging.sequence_dropout(views, p, seed, keep=key_sequences(r))` | Eğitim örneğinde `p` olasılıkla bir sekansı çıkarır; model her zaman beş sekans görmeye alışmaz. `keep` ile sorunun gerektirdiği sekans korunur (çıkarılırsa model görmeden tahmin etmeyi öğrenir). |
| Sekans çıkarma ölçümü | `ExperimentConfig(drop_sequences=('T1c',))` | Ölçümde o sekans hiç verilmez. Tam girdiyle farkı, o sekansın hangi soru türleri için gerekli olduğunu gösterir. |

`mrvqa.evaluate.sequence_breakdown` ek ölçüm verir: gereken sekans verildiğinde ve eksikken doğruluk, `sequence_focus` değerine göre doğruluk, modelin söylediği sekansların kayıtla örtüşmesi.

**Sınır:** `sequence_focus` kesin doğru değildir; 20.830 kaydın yalnızca 3.116'sında sekans raporda açıkça yazıyor, kalanı kuraldan ya da soruyu yazan modelden gelir (`sequence_source`). "Gereken sekans" isabetini raporlarken `sequence_source='report'` olan kayıtları ayrıca ver. Sekans çıkarma ölçümü bu alana dayanmaz.

Önbellek ayarlara göre ayrılır (ör. `slices_aligned_s5_px384/`). Varsayılanı değiştirirsen yeni kesitler çıkarılır, eskiler bozulmaz; değişikliği sonuç raporunda yaz.

## 4. Koşu adlandırma ve dosyalar

`run_name` = `<yöntem>_<örneklem>`. Örnekler: `zeroshot_valmini`, `zeroshot_testmini`, `lora150_valmini`, `noalign_testmini`.

| Ne | Nerede | Repoya girer mi? |
|---|---|---|
| Tahminler (`predictions.jsonl`) | Drive: `mrvqa_runs/<model>/<sahip>_<koşu>/` | Hayır |
| Ayarlar (`config.json`) | Drive, aynı klasör | İstersen |
| Ölçüm (`metrics.json`) | Drive, aynı klasör | **Evet:** `models/<model>/results/<sahip>_<koşu>/metrics.json` |
| Checkpoint, adaptör | Drive: `mrvqa_runs/...` | **Hayır** (lisans + boyut) |
| Kesit/hacim önbelleği | Drive: `mrvqa_cache/` | **Hayır** (MR görüntüsü) |
| Örneklem dosyaları | `samples/` | Evet |

Aynı `run_name` ile tekrar çalıştırınca kayıtlı tahminler atlanır, kaldığı yerden devam eder. Yeni bir deneme için yeni bir ad ver.

## 5. Sonuç raporlama

Her koşudan sonra:

1. `metrics.json` dosyasını `models/<model>/results/<sahip>_<koşu>/` altına koy.
2. Model klasörünün `README.md` dosyasındaki sonuç tablosuna bir satır ekle:
   - model ve boyut, sıfır atış ya da ince ayar, örneklem;
   - mikro ve makro doğruluk, ikisinin tabanı;
   - etiketi çıkarılamayan cevap oranı (`unparsed_rate`);
   - GPU ve süre;
   - girdi tasarımı: kaç seri ve kesit, hizalı mı, 2B mi 3B mi.
3. Ortak tabloyu güncelle: `python scripts/update_leaderboard.py` → [results/LEADERBOARD.md](../results/LEADERBOARD.md).
4. PR aç (bkz. [CONTRIBUTING.md, 6. bölüm](../CONTRIBUTING.md#6-sonuç-eklemek)).

**Her zaman sıfır atış sonucunu da raporla**; ince ayarın katkısı ancak böyle görülür.

## 6. Git çalışma düzeni

Ayrıntı ve gerekçeler: [CONTRIBUTING.md](../CONTRIBUTING.md). Özet:

- **Dal:** Herkes kendi dalında çalışır: model işi `<adin>/<model>` (ör. `ibrahim/medgemma_1_5`), ortak kod ya da belge `<adin>/<konu>`. `main`e doğrudan push edilmez; PR ile girilir, CI yeşil ve kod sahibinin onayı gerekir.
- **Commit mesajı:** `<tür>(<kapsam>): <açıklama>`, ör. `results(medgemma_1_5): zeroshot_valmini`.
- **Notebook çıktıları:** Çıktılarda MR kesitleri, soru metinleri ve rapor alıntıları olabilir; repoya girmez. `pre-commit install` yaptıysan commit'te otomatik temizlenir; Colab'dan kaydederken *Düzenle → Çıktıların tümünü temizle*. CI temiz olmayan notebook'u reddeder.
- **Veri:** `.gitignore` ve pre-commit'in veri engeli veri, görüntü, tahmin ve ağırlık dosyalarını durdurur; yine de `git status` ile kontrol et.
- **Ortak kod:** `mrvqa/` paketinde bir değişiklik herkesi etkiler. Ayrı bir PR aç; `pytest` ve `pre-commit run --all-files` geçsin; deneyin anlamını (istem, etiketler, ölçü, örneklemler, görüntü hazırlığı) değiştirme; CHANGELOG'a yaz.

## 7. Colab kurulumu (bir kez)

1. **GitHub token:** GitHub → Settings → Developer settings → Fine-grained token. Yalnızca bu repo, *Contents: Read-only*.
2. **Colab Secrets:** Colab → sol menüde anahtar simgesi (Secrets).
   - `GH_TOKEN` olarak ekle ve notebook erişimini aç.
   - Kapılı modeller için `HF_TOKEN` (Hugging Face → Settings → Access Tokens) ekle; modelin sayfasında koşulları kabul et.
3. **Drive:** Paylaşılan `Bitirme Projesi` klasörünü Drive'ına kısayol olarak ekle (bkz. [VERI_KAYNAKLARI.md](VERI_KAYNAKLARI.md) 2.2).
4. **Notebook'u aç:** Colab → *Dosya → Not defteri aç → GitHub* → `BARD48/Mr_Rate_Chat` (özel repo için GitHub hesabını bağla) → kendi model klasöründeki `starter.ipynb`.
