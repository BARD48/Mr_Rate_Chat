"""Drive yolları. Varsayılanlar Colab içindir; kendi Drive yapın farklıysa notebook'ta Paths(...) ile değiştir."""
import os
from dataclasses import dataclass, field


@dataclass
class Paths:
    drive_root: str = '/content/drive/MyDrive/Bitirme Projesi'
    qa_dir: str = field(default='')          # soru-cevap dosyaları (qa_train.jsonl.gz, qa_val.jsonl, qa_test.jsonl)
    data_root: str = field(default='')       # MR arşivleri (*_mri_only.zip); kayıtlardaki images.*_archive buna göre göreli
    cache_dir: str = field(default='')       # ortak kesit/hacim önbelleği: bir kez çıkarılan kesiti herkes kullanır
    runs_dir: str = field(default='')        # deney çıktıları (tahminler, checkpoint, adaptör)

    def __post_init__(self):
        r = self.drive_root
        self.qa_dir = self.qa_dir or f'{r}/zorlastirilmis_set_20830'
        self.data_root = self.data_root or f'{r}/data/Mr-Rate/MR-RATE_Longitudinal_8374'
        self.cache_dir = self.cache_dir or f'{r}/mrvqa_cache'
        self.runs_dir = self.runs_dir or f'{r}/mrvqa_runs'

    def check(self, need_images=True):
        problems = [f'{name}: {p}' for name, p in (('qa_dir', self.qa_dir), ('data_root', self.data_root))
                    if (name == 'qa_dir' or need_images) and not os.path.isdir(p)]
        if problems:
            raise FileNotFoundError('Klasör bulunamadı (Drive kısayolunu ekledin mi?):\n  ' + '\n  '.join(problems))
        for p in (self.cache_dir, self.runs_dir):
            os.makedirs(p, exist_ok=True)
        return self


def mount_colab():
    """Colab'da Drive'ı bağlar; Colab dışında hiçbir şey yapmaz."""
    try:
        from google.colab import drive
    except ImportError:
        return False
    drive.mount('/content/drive')
    return True
