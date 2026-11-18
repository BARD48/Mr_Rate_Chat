"""Model sözleşmesi: her model bu sınıflardan birini genişletir ve yalnızca modele özgü kısmı yazar.

| Yol | Sınıf | Yazman gereken |
|---|---|---|
| 1. doğrudan soru-cevap | `VQAModel` | `predict(record, ctx)` |
| 2. çalışma başına rapor | `StudyReportModel` | `generate_study_report(archive, ctx)` |
| 2. çift başına değişim raporu | `PairReportModel` | `generate_pair_report(record, ctx)` |
| 3. ölçüm -> rapor | `MeasurementModel` | `measure(archive, ctx)`, `describe(measurements, archive, ctx)` |

Ağırlıklar `load(ctx)` içinde yüklenir; `Experiment` gerekince çağırır. `load` içinde oluşturulan öznitelikler
`unload()` ile silinir ve GPU belleği boşaltılır (2. yolda cevaplayıcı yüklenmeden önce).
"""

from __future__ import annotations

import gc
import sys
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from ..data import Record, by_case

if TYPE_CHECKING:
    from ..config import ExperimentConfig
    from ..imaging.prep import MRIPreparer
    from ..paths import Paths
    from ..prompts import PromptBuilder


@dataclass
class ModelContext:
    """Modelin ihtiyaç duyduğu ortak parçalar (Experiment kurar)."""

    config: ExperimentConfig
    paths: Paths
    prep: MRIPreparer
    prompts: PromptBuilder

    @property
    def labels(self) -> Any:
        return self.prompts.labels


class BaseModel(ABC):  # noqa: B024 - soyut yöntemler alt sınıflarda (VQAModel, ReportModel)
    """Bütün modellerin ortak tabanı."""

    #: Kayıt adı; `@register('<ad>')` atar (genellikle model klasörünün adı).
    name: ClassVar[str] = ''
    #: Yol numarası: 1 (doğrudan soru-cevap), 2 (rapor -> cevap), 3 (ölçüm -> rapor -> cevap).
    pathway: ClassVar[int] = 0
    #: Kullanılan ağırlık/sürüm; config.json ve metrics.json'a yazılır.
    model_id: str = ''

    _loaded: bool = False
    _loaded_attrs: frozenset[str] = frozenset()

    def __init__(self, **overrides: Any) -> None:
        """Sınıf özniteliklerini örnek başına değiştirmek için: `MedGemma(max_new_tokens=120)`."""
        for k, v in overrides.items():
            if not hasattr(type(self), k):
                raise AttributeError(f'{type(self).__name__} içinde {k!r} diye bir ayar yok')
            setattr(self, k, v)

    def __repr__(self) -> str:
        state = 'yüklü' if self._loaded else 'yüklü değil'
        return f'{type(self).__name__}(name={self.name!r}, model_id={self.model_id!r}, {state})'

    # ---- yaşam döngüsü
    def load(self, ctx: ModelContext) -> None:  # noqa: B027 - isteğe bağlı kanca
        """Ağırlıkları yükle (varsayılan: hiçbir şey)."""

    def ensure_loaded(self, ctx: ModelContext) -> None:
        """Model yüklü değilse `load(ctx)` çağırır; `load`ın eklediği öznitelikleri hatırlar."""
        if self._loaded:
            return
        before = set(vars(self))
        self.load(ctx)
        self._loaded_attrs = frozenset(set(vars(self)) - before)
        self._loaded = True

    def unload(self) -> None:
        """`load` ile oluşturulan her şeyi siler ve GPU belleğini boşaltır."""
        for attr in self._loaded_attrs:
            self.__dict__.pop(attr, None)
        self._loaded_attrs = frozenset()
        self._loaded = False
        gc.collect()
        torch = sys.modules.get('torch')
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---- girdi hazırlığı ve kayıt
    def prepare(self, records: Sequence[Record], ctx: ModelContext) -> None:  # noqa: B027 - isteğe bağlı kanca
        """Tahminden önce gereken girdileri hazırla (varsayılan: hiçbir şey)."""

    def run_config(self) -> dict[str, Any]:
        """config.json'a yazılacak modele özgü ayarlar."""
        return dict(model_id=self.model_id)


class VQAModel(BaseModel):
    """1. yol: model görüntüleri ve soruyu görür, `Label: <etiket>` ile başlayan cevap yazar."""

    pathway: ClassVar[int] = 1

    def prepare(self, records: Sequence[Record], ctx: ModelContext) -> None:
        """Varsayılan: 2B kesitleri hazırlar (ortak önbellek). 3B modeller bunu değiştirir."""
        ctx.prep.prepare(records, workers=ctx.config.workers)

    @abstractmethod
    def predict(self, record: Record, ctx: ModelContext) -> str | None:
        """Ham cevap metni; girdi yoksa None (eksik tahmin sayılır).

        Görüntüler: `ctx.prep.views(record)`; hazır sohbet mesajları: `ctx.prompts.chat(record, views)`.
        """


class ReportModel(BaseModel):
    """2. yol: model rapor yazar; ortak metin cevaplayıcı rapordan soruyu cevaplar.

    Raporlar birim (unit) başına üretilir ve `generated_reports.json`a tek tek yazılır (kopmaya dayanıklı).
    """

    pathway: ClassVar[int] = 2

    @abstractmethod
    def report_units(self, records: Sequence[Record]) -> list[tuple[str, Any]]:
        """[(rapor anahtarı, üretim girdisi)] — sırası rapor üretim sırasıdır."""

    @abstractmethod
    def generate_report(self, unit: Any, ctx: ModelContext) -> str:
        """Bir birim için rapor metni."""

    @abstractmethod
    def answer_prompt(self, record: Record, reports: dict[str, str], ctx: ModelContext) -> str:
        """Cevaplayıcıya verilecek istem."""


class StudyReportModel(ReportModel):
    """2. yol, çalışma başına bulgu raporu (NeuroVFM-LLM, AutoRG-Brain, PIRTA, Brainfound...).

    Cevaplayıcı önceki ve güncel çalışmanın raporlarını görür.
    """

    def report_units(self, records: Sequence[Record]) -> list[tuple[str, Any]]:
        studies = sorted({a for r in records for a in (r['images']['prior_archive'], r['images']['current_archive'])})
        return [(a, a) for a in studies]

    def generate_report(self, unit: Any, ctx: ModelContext) -> str:
        return self.generate_study_report(unit, ctx)

    @abstractmethod
    def generate_study_report(self, archive: str, ctx: ModelContext) -> str:
        """Tek çalışma için rapor. Çalışma klasörü: `ctx.prep.export_study(archive)`."""

    def answer_prompt(self, record: Record, reports: dict[str, str], ctx: ModelContext) -> str:
        return ctx.prompts.report_answer(
            record, reports[record['images']['prior_archive']], reports[record['images']['current_archive']]
        )


class PairReportModel(ReportModel):
    """2. yol, çift başına değişim (interval-change) raporu (BrainDiff)."""

    def report_units(self, records: Sequence[Record]) -> list[tuple[str, Any]]:
        return [(case_id, rs[0]) for case_id, rs in sorted(by_case(records).items())]

    def generate_report(self, unit: Any, ctx: ModelContext) -> str:
        return self.generate_pair_report(unit, ctx)

    @abstractmethod
    def generate_pair_report(self, record: Record, ctx: ModelContext) -> str:
        """Çift için değişim raporu. Girdi: `ctx.prep.export_study(...)` ya da `ctx.prep.export_pair_volumes(...)`."""

    def answer_prompt(self, record: Record, reports: dict[str, str], ctx: ModelContext) -> str:
        return ctx.prompts.report_answer(record, None, None, interval_text=reports[record['case_id']])


class MeasurementModel(StudyReportModel):
    """3. yol: segmentasyon + ölçüm -> yapılandırılmış kanıt -> rapor -> ortak cevaplayıcı (BTReport).

    Rapor `describe(measure(...))` ile üretilir; iki tarihin ölçümlerini karşılaştırmak için `answer_prompt`
    değiştirilebilir.
    """

    pathway: ClassVar[int] = 3

    @abstractmethod
    def measure(self, archive: str, ctx: ModelContext) -> dict[str, Any]:
        """Çalışmadan ölçümler (ör. tümör maskesi hacmi, çaplar)."""

    @abstractmethod
    def describe(self, measurements: dict[str, Any], archive: str, ctx: ModelContext) -> str:
        """Ölçümlerden rapor metni."""

    def generate_study_report(self, archive: str, ctx: ModelContext) -> str:
        return self.describe(self.measure(archive, ctx), archive, ctx)
