"""mrvqa: boylamsal beyin MR soru-cevabı için ortak kod.

Veri okuma, örneklem seçimi, MR kesit/hacim hazırlama, istem kurma, tahmin kaydı ve değerlendirme. Her model
notebook'u bu paketi kullanır; böylece bütün modeller aynı soruları, aynı görüntü hazırlığını ve aynı ölçüyü kullanır.

Hızlı kullanım:

    from mrvqa import Experiment, ExperimentConfig, Paths, VQAModel, register

    cfg = ExperimentConfig(owner='adin', model='model_adi', run_name='zeroshot_valmini', split='val', sample='val_mini_50')
    exp = Experiment(cfg, Paths().check())

    @register('model_adi')
    class MyModel(VQAModel):
        def predict(self, record, ctx): ...

    metrics = exp.run(MyModel())

Ayrıntı: docs/MIMARI.md, CONTRIBUTING.md ve docs/DENEY_PROTOKOLU.md.
"""

from .config import ExperimentConfig, five_sequence_budget
from .experiment import Experiment, ReportStore
from .imaging import MRIPreparer
from .log import install_default_handler, set_verbosity
from .models import (
    BaseModel,
    MeasurementModel,
    ModelContext,
    PairReportModel,
    ReportModel,
    StudyReportModel,
    VQAModel,
    available_models,
    create_model,
    get_model,
    register,
)
from .paths import Paths, mount_colab
from .prompts import PromptBuilder
from .runs import Run

__version__ = '0.2.0'

install_default_handler()

__all__ = [
    'BaseModel',
    'Experiment',
    'ExperimentConfig',
    'five_sequence_budget',
    'MRIPreparer',
    'MeasurementModel',
    'ModelContext',
    'PairReportModel',
    'Paths',
    'PromptBuilder',
    'ReportModel',
    'ReportStore',
    'Run',
    'StudyReportModel',
    'VQAModel',
    '__version__',
    'available_models',
    'create_model',
    'get_model',
    'mount_colab',
    'register',
    'set_verbosity',
]
