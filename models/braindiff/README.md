# BrainDiff

| | |
|---|---|
| **Sahip** | Yusuf Demiray |
| **Yol** | 2. yol: çift için değişim raporu → ortak cevaplayıcı |
| **Kaynak** | https://github.com/jhuldr/BrainDiff (commit `e9f15f1`) · https://huggingface.co/kkpatel25/BrainDiff · arXiv:2609.00593 |
| **GPU** | Model: A100 (40 GB), yüksek RAM; L4 ve T4 yetmez (Qwen3-14B tek başına ~30 GB). Ön işleme: herhangi bir GPU |
| **Notebook** | [`starter.ipynb`](starter.ipynb) |
| **Durum (14.12.2026)** | Model hücresi yazıldı. **Colab'da gerçek veri ve gerçek modelle henüz çalıştırılmadı**; sonuç yok |

Bu notebook modeli **eğitmez**: BrainDiff'i yayımlanmış ağırlıklarıyla çalıştırır (sıfır atış) ve sorularımızda ölçer.

## Çalıştırmadan önce

1. **Hugging Face erişimi.** İki kapılı deponun sayfasında koşulları kabul et, sonra Colab > Secrets'a `HF_TOKEN` ekle:
   - [`mlinslab/neurovfm-encoder`](https://huggingface.co/mlinslab/neurovfm-encoder) (görüntü kodlayıcısı)
   - [`mlinslab/neurovfm-llm`](https://huggingface.co/mlinslab/neurovfm-llm) (bağlayıcı ve Qwen3-14B, ~30 GB)

   BrainDiff'in kendi ağırlıkları (`kkpatel25/BrainDiff`) açık.
2. **Ön işleme.** GPU'lu bir oturumda (T4 ya da L4 yeter) notebook'u ön işleme hücresine (`exp.prepare_images(model)`) kadar çalıştır. Model gerekmez. Sonuç Drive'daki ortak önbelleğe yazılır ve çalışma başına bir kez yapılır. CPU oturumunda yapma: HD-BET CPU'da çok yavaş, Mac'teki CPU denemesinde hiç ilerlemedi. Hücre ilk çalıştırmada araçları kurar; kurulum `numpy` sürümünü değiştirdiği için "çalışma zamanını yeniden başlat" diyerek durur. Yeniden başlatıp hücreleri baştan çalıştır; ikinci seferde kurulum tekrarlanmaz.
3. **Model.** A100, yüksek RAM oturumunda: `exp.preview(model)` → `exp.generate_reports(model)` → `exp.run(model)`. Hücre GPU belleği 35 GB'ın altındaysa ağırlıkları indirmeden durur.

## Girdi: Drive arşivlerinden şablon uzayına

BrainDiff, MNI şablon uzayına hizalı (193×229×193, 1 mm), kafatası çıkarılmış hacim ister. Drive'daki arşivler hasta uzayında ve ham. Hücre her çalışmayı BrainDiff'in kendi ön işlemesindeki adımlarla (`dataset/bind_register.py`) dönüştürür:

| Adım | Ne yapılır | Araç |
|---|---|---|
| 1. Seri seçimi | Her sekanstan (T1, kontrastlı T1, T2, FLAIR) en ince kesitli seri; eşitlikte eksenel > sagital > koronal | arşivdeki NIfTI başlıkları |
| 2. Beyin maskesi | Merkez seride (T1; yoksa kontrastlı T1, FLAIR, T2) maske | HD-BET |
| 3. Çalışma içi hizalama | Diğer seriler merkeze rijit hizalanır, maske hepsine uygulanır | ANTs (`Rigid`, Mattes) |
| 4. Şablona hizalama | Maskeli merkez şablona afin hizalanır; aynı dönüşüm bütün serilere uygulanır | ANTs (`Affine`), TemplateFlow `MNI152NLin2009cSym` |

- **Önbellek:** `mrvqa_cache/braindiff_mni/<çalışma>/{T1w,T1ce,T2w,FLAIR}.nii.gz`. Ham seriler Drive'a kopyalanmaz: seçilen seriler arşivden doğrudan okunur. Hacimler int16 saklanır; dört sekanslı bir çalışma yaklaşık 15 MB tutar (yerel ölçüm), `val_mini_50` için toplam en çok 1,5 GB. Yanındaki `series.json` seçilen serileri, kesit kalınlığını, hizalama göstergesini (`template_corr`: şablon beyniyle korelasyon) ve beyin hacmini (`brain_ml`) tutar. `template_corr` merkez seri T1 olduğunda anlamlıdır; merkez FLAIR ya da T2 ise kontrast farklı olduğu için düşük ya da negatif çıkabilir.
- **Hata:** ön işlemesi hata veren çalışma `error.txt` ile işaretlenir ve o çift için rapor üretilmez; koşu durmaz. Yeniden denemek için `BrainDiff(retry_errors=True)`.
- **Kontrastlı T1:** adı `-N` ile biten T1 serisi (ör. `t1w-raw-axi-2`); yoksa verilmez. Veride kontrast bilgisi yok ([docs/VERI_KAYNAKLARI.md](../../docs/VERI_KAYNAKLARI.md), 4.4).
- **Modele verilenler:** yalnızca iki çekimde de bulunan sekanslar (BrainDiff'in kuralı). Ortak sekans yoksa rapor üretilmez.
- **Önceki rapor:** verilmez; istem `Prior report: not available.` olur (aşağıda, "Karar bekleyenler").
- **Çözümleme:** açgözlü, tekrar cezası 1,1, en çok 640 yeni belirteç (makaledeki ayar). Modelin durum satırı rapora eklenir: `Change status: NEW. WORSENED. No other interval change.`

`ExperimentConfig`'teki kesit ayarları (`align`, `slices_per_series`, `img_size`, `max_series`) bu modelde kullanılmaz.

## Sınananlar ve sınanmayanlar

**Yerelde sınandı** (MNI kafa şablonundan türetilmiş sahte çekimlerle; ANTs, HD-BET, BrainDiff ve NeuroVFM'in gerçek koduyla):
- **Hizalama (gerçek ANTs).** Bilinen miktarda döndürülüp kaydırılmış, farklı kesit kalınlığında, ters yönde saklanmış ve 4B sahte çekimler şablon ızgarasına geri oturdu (beklenen görüntüyle korelasyon en az 0,91).
- **Sağ-sol korunuyor.** Beynin soluna konan işaret ön işlemeden sonra da solda.
- **Beyin maskesi (gerçek HD-BET, Mac GPU'su).** Şablon kafasında bilinen maskeyle Dice 0,99.
- Seri seçimi ve 4B serilerin ilk hacminin alınması.
- Girdinin BrainDiff'in kendi koduyla kurulması: seri başına 2016 × 1024 belirteç, modalite dizinleri, istemdeki yer tutucu sayısı.
- `neurovfm` paketinin kurulmadan, yalnızca ViT ve perceiver modülleriyle içe aktarılması.
- Uçtan uca akış sahte ağla: ön işleme → rapor → ortak cevaplayıcı → `metrics.json`; hata veren çalışmanın koşuyu durdurmaması.

**Gerçek veride kontrol edildi (14.12.2026, Colab, GPU'suz oturum; yalnızca okuma):**
- `val_mini_50`: 50 çiftin 50'si bulundu; 95 çalışmanın arşivi yerinde (ortalama 135 MB).
- Seçilebilen sekanslar: T1 95, T2 93, FLAIR 93, kontrastlı T1 78 çalışmada.
- Çiftlerde ortak sekans: 38 çiftte dördü, 10 çiftte üçü, 1 çiftte ikisi, 1 çiftte biri. Her çift için rapor üretilebilir.
- Ön işleme araçları Colab'ın Python 3.13'ünde kurulabiliyor (deneme kurulumu; gerçek kurulum yapılmadı).

**Colab'da ilk çalıştırmada doğrulanacak:**
- **flash-attn derlemesi** (en olası sorun; aşağıda "Kurulum riski").
- **Gerçek çekimlerde ön işleme kalitesi.** İlk çalışmalarda `series.json` içindeki `template_corr` ve `brain_ml` değerlerine bak; birkaç hacmi gözle kontrol et.
- **Ön işleme süresi.** Ölçülmedi; çalışma başına dakikalar sürebilir.
- **GPU belleği.** ~32 GB tahmin; ölçülmedi.
- **Raporların kalitesi.** İlk çiftlerde `exp.preview` çıktısını elle oku.

## Karar bekleyenler ve riskler

1. **Önceki rapor (ekip kararı).** BrainDiff, önceki çalışmanın raporunu girdi alacak biçimde eğitildi. Sorularımız iki çalışmanın raporlarından yazıldığı için önceki raporu vermek bazı cevapları sızdırır. Şimdilik verilmiyor; bu, modeli eğitildiği koşulun dışında çalıştırır ve sonucu düşürebilir. Verilecekse `prior_report` yöntemi doldurulur ve sonuç raporunda yazılır.
2. **Eğitim örtüşmesi belirsiz.** BrainDiff, BIND verisinin yanında MR-RATE çiftleriyle de eğitildi. Kendi val/test hastalarını eğitimden çıkardı (`dataset/build_stage1.py`, `holdouts`), ama bu listenin bizim val/test hastalarımızla aynı olduğu doğrulanmadı. Sonuç raporlanmadan önce yazarlara sorulmalı ya da sınır olarak yazılmalı.
3. **Hizalama tekrarlanabilir değil.** ANTs her çalıştırmada biraz farklı sonuç verebilir (BrainDiff'in `docs/REPRODUCTION.md` dosyası da bunu yazıyor). Önbellekteki hacimler silinmedikçe aynı kalır.
4. **Kontrastlı T1 sezgisi.** Kontrast öncesi ve sonrası T1 farklı düzlemlerde çekildiyse ikisi de eksiz adla gelir; bu durumda yalnızca biri T1 olarak verilir, kontrastlı T1 verilmez.
5. **2. yolun dezavantajı.** Model raporu soruyu görmeden yazar ([docs/MODEL_PLANI.md](../../docs/MODEL_PLANI.md), 3. bölüm).

## Kurulum riski: flash-attn

NeuroVFM'in görüntü kodlayıcısı flash-attn'ı (v2.6.3) kaynak koddan derlenmiş ister: çekirdeğin yanında `fused_dense_lib` uzantısı ve Triton layer norm gerekir. Hazır tekerlek yok.

- **İlk oturum:** hücre flash-attn ve `fused_dense_lib`'i derler (onlarca dakika) ve tekerlekleri `mrvqa_cache/braindiff_wheels/` altına kaydeder.
- **Sonraki oturumlar:** aynı Python ve torch sürümünde tekerlekler doğrudan kurulur. Colab torch'u güncellerse yeniden derlenir.
- **Sürüm:** hücre önce NeuroVFM'in istediği v2.6.3'ü derlemeyi dener; derlenmezse en yeni sürümü (v2.8.3.post2) dener (`FLASH_ATTN_REFS`). Kurulan sürüm `config.json`a yazılır. Colab şu an Python 3.13 ve torch 2.14 kullanıyor; v2.6.3'ün bunlarla derlenip derlenmeyeceği denenmedi. BrainDiff'in yazarları torch 2.12 + CUDA 13.0 ile çalıştırdığını yazıyor, flash-attn sürümünü yazmıyor.

`neurovfm` paketi `pip` ile kurulmaz: pyproject'i Python 3.10.14 ve torch 2.5.0'a sabit. Hücre depoyu klonlar ve yalnızca gereken iki modülü yol üzerinden içe aktarır.

## Sonuçlar

Her koşunun `metrics.json` dosyası `results/<sahip>_<koşu>/` altında. Tabloya bir satır ekle (kurallar: [docs/DENEY_PROTOKOLU.md](../../docs/DENEY_PROTOKOLU.md)).

| Koşu | Örneklem | Sıfır atış / ince ayar | Girdi (seri × kesit, hizalı?, 2B/3B) | Makro | Mikro | Taban (mikro / makro) | Ayrıştırılamayan | GPU / süre | Not |
|---|---|---|---|---:|---:|---|---:|---|---|
| | | | | | | | | | |

## Notlar

- **Sürümler (14.12.2026):** BrainDiff `e9f15f1`, NeuroVFM `7c4143a`; hücre bu commit'lere sabit. flash-attn: v2.6.3, olmazsa v2.8.3.post2.
- **BrainDiff README'sindeki NeuroVFM adresi çalışmıyor** (`github.com/mlinslab/neurovfm`); doğrusu `github.com/MLNeurosurg/neurovfm`.
- **Drive kotası.** Önbellek ve koşu çıktıları paylaşılan klasöre yazılsa da yazanın kotasından düşer (ücretsiz hesapta 15 GB).
- **Hazır şablon türevi kullanılmadı.** MR-RATE'in şablona hizalı resmî türevi (`Forithmus/MR-RATE-atlas`) var; ekip kararıyla girdi Drive'daki arşivlerden üretiliyor.
- **İnce ayar yok.** BrainDiff'in eğitim kodu açık ama hedef olarak yeniden yazılmış raporlar ister; bizde yalnızca sıfır atış kullanılıyor.
