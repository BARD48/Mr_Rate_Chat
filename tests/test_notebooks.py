"""Notebook'lar: yapı denetimi ve sentetik veriyle çalıştırma.

- Her notebook geçerli, çıktısız, derlenebilir; yalnızca var olan ve eskimemiş `mrvqa` adlarını kullanır.
- Starter'lar ve ortak hazırlık notebook'u, kurulum hücresi atlanıp ⚠️ model hücresi sahte modelle değiştirilerek
  baştan sona çalıştırılır (GPU ve gerçek model gerekmez).
- `MRVQA_TINY_MODELS=1` ise MedGemma ve Qwen pilotunun gerçek model kodu küçük rastgele modellerle de çalıştırılır.
"""

from __future__ import annotations

import ast
import glob
import importlib
import os
import re

import nbformat
import pytest
from _synth import FakeAnswerer, build_project

import mrvqa

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTEBOOKS = sorted(
    p for p in glob.glob(os.path.join(ROOT, '**', '*.ipynb'), recursive=True) if '.ipynb_checkpoints' not in p
)
STARTERS = sorted(glob.glob(os.path.join(ROOT, 'models', '*', 'starter.ipynb')))
PREP_NB = os.path.join(ROOT, 'notebooks', '00_ortak_hazirlik.ipynb')
PILOT_NB = os.path.join(ROOT, 'models', 'qwen3vl_lora', 'pilot_colab.ipynb')
LINGSHU_NB = os.path.join(ROOT, 'models', 'lingshu', 'lora_colab.ipynb')
DEPRECATED = re.compile(
    r'\bMRIPrep\b|\bchat_messages\b|\btext_only_prompt\b|\bquestion_text\b|\bparse_label\b|mrvqa\.mri\b|\bprep\.PAIR\b|\bprep\.SL\b'
)
BASES = ('VQAModel', 'StudyReportModel', 'PairReportModel', 'MeasurementModel')


def rel(p: str) -> str:
    return os.path.relpath(p, ROOT)


def tags(cell) -> set[str]:
    return set(cell.get('metadata', {}).get('tags', []))


def python_source(cell) -> str:
    """IPython kabuk/büyü satırlarını (`!pip`, `%...`) çıkarılmış kod."""
    return '\n'.join('' if line.lstrip().startswith(('!', '%')) else line for line in cell.source.splitlines())


def code_cells(nb):
    return [c for c in nb.cells if c.cell_type == 'code']


@pytest.mark.parametrize('path', NOTEBOOKS, ids=rel)
def test_notebook_is_valid_clean_and_compiles(path):
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    for i, c in enumerate(code_cells(nb)):
        assert not c.outputs, f'{rel(path)} hücre {i}: çıktı temizlenmemiş'
        assert c.execution_count is None, f'{rel(path)} hücre {i}: execution_count temizlenmemiş'
        ast.parse(python_source(c), filename=f'{rel(path)}:{i}')


@pytest.mark.parametrize('path', NOTEBOOKS, ids=rel)
def test_notebook_uses_current_api(path):
    nb = nbformat.read(path, as_version=4)
    src = '\n'.join(python_source(c) for c in code_cells(nb))
    assert not DEPRECATED.search(src), f'{rel(path)} eskimiş ad kullanıyor: {DEPRECATED.search(src).group(0)}'
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split('.')[0] == 'mrvqa':
            module = importlib.import_module(node.module)
            for alias in node.names:
                assert hasattr(module, alias.name), f'{rel(path)}: {node.module}.{alias.name} yok'
    assert 'ExperimentConfig(' in src and 'Experiment(' in src
    assert sum('setup' in tags(c) for c in nb.cells) == 1
    assert sum('parameters' in tags(c) for c in nb.cells) == 1


@pytest.mark.parametrize('path', [*STARTERS, PILOT_NB, LINGSHU_NB], ids=rel)
def test_model_cell_registers_configured_model(path):
    nb = nbformat.read(path, as_version=4)
    model_cells = [c for c in nb.cells if 'model' in tags(c)]
    assert model_cells, 'modele özgü hücre "model" etiketiyle işaretlenmeli'
    params = next(c for c in nb.cells if 'parameters' in tags(c)).source
    model_name = re.search(r"model='(\w+)'|MODEL = '(\w+)'|OWNER, MODEL = '\w+', '(\w+)'", params)
    registered = re.findall(r"@register\('(\w+)'\)", model_cells[0].source)
    assert registered and model_name and registered[0] in model_name.groups()
    assert re.search(rf'class \w+\(({"|".join(BASES)})\)', model_cells[0].source)


# ---------------------------------------------------------------------------- çalıştırma
def _fake_model_cell(base: str, name: str) -> str:
    bodies = {
        'VQAModel': """
    def predict(self, record, ctx):
        views = ctx.prep.views(record)
        if not views:
            return None
        msgs, images = ctx.prompts.chat(record, views)
        return 'Label: ' + ctx.labels[record['question_type']][0]
""",
        'StudyReportModel': """
    def generate_study_report(self, archive, ctx):
        return 'study ' + ' '.join(sorted(os.listdir(ctx.prep.export_study(archive))))
""",
        'PairReportModel': """
    def generate_pair_report(self, record, ctx):
        return 'pair ' + record['case_id']
""",
        'MeasurementModel': """
    def measure(self, archive, ctx):
        return {'n': len(os.listdir(ctx.prep.export_study(archive)))}

    def describe(self, measurements, archive, ctx):
        return f"{measurements['n']} files"
""",
    }
    return f"""import os
from mrvqa import {base}, register

@register('{name}')
class FakeModel({base}):
    model_id = 'fake/{name}'
{bodies[base]}
model = FakeModel()
"""


def _run_notebook(path: str, repo_dir: str, replace_model: bool = True, patch=None) -> dict:
    nb = nbformat.read(path, as_version=4)
    ns: dict = {'REPO_DIR': repo_dir, '__name__': '__main__'}
    for i, cell in enumerate(code_cells(nb)):
        t = tags(cell)
        if t & {'setup', 'display'}:
            continue
        src = python_source(cell)
        if 'model' in t and replace_model:
            base = re.search(rf'class \w+\(({"|".join(BASES)})\)', src).group(1)
            src = _fake_model_cell(base, ns['cfg'].model)
        if patch:
            src = patch(i, cell, src, ns)
        exec(compile(src, f'{rel(path)}:{i}', 'exec'), ns)
    return ns


@pytest.fixture
def notebook_env(tmp_path, monkeypatch):
    project = build_project(str(tmp_path))
    monkeypatch.setenv('MRVQA_DRIVE_ROOT', project.drive)
    monkeypatch.setattr('mrvqa.answerer.TextAnswerer', FakeAnswerer)
    return project


@pytest.mark.parametrize('path', STARTERS, ids=rel)
def test_starter_runs_end_to_end_with_fake_model(path, notebook_env):
    ns = _run_notebook(path, notebook_env.repo_dir)
    metrics = ns['metrics']
    cfg = ns['cfg']
    assert metrics['result']['n'] > 0
    assert metrics['model'] == cfg.model and metrics['owner'] == cfg.owner and metrics['run'] == cfg.run_name
    run_dir = os.path.join(notebook_env.drive, 'mrvqa_runs', cfg.model, cfg.run_id)
    assert os.path.exists(os.path.join(run_dir, 'metrics.json'))


def test_shared_prep_notebook_runs(notebook_env, capsys):
    _run_notebook(PREP_NB, notebook_env.repo_dir)
    out = capsys.readouterr().out
    assert 'val_mini_50' in out and 'QC geçen' in out
    cache = os.path.join(notebook_env.drive, 'mrvqa_cache')
    assert glob.glob(os.path.join(cache, 'slices_aligned_s5_px384', '*', 'manifest.json'))


# ---------------------------------------------------------------------------- küçük gerçek modeller (isteğe bağlı)
tiny = pytest.mark.skipif(os.environ.get('MRVQA_TINY_MODELS') != '1', reason='MRVQA_TINY_MODELS=1 değil')
TINY_GEMMA = 'trl-internal-testing/tiny-Gemma3ForConditionalGeneration'
TINY_QWEN = 'trl-internal-testing/tiny-Qwen3VLForConditionalGeneration'
TINY_QWEN25 = 'trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration'  # Lingshu'nun mimarisi


@pytest.fixture
def fake_colab(monkeypatch):
    """Colab'a özgü parçalar: HF girişi atlanır."""
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, 'login', lambda *a, **k: None)


def _no_colab(src: str) -> str:
    """Colab Secrets yerine boş değer; küçük modeller CPU'da (Mac'te MPS belleği yetmeyebilir)."""
    return src.replace(
        'from google.colab import userdata', "userdata = __import__('types').SimpleNamespace(get=lambda key: None)"
    ).replace("device_map='auto'", "device_map='cpu'")


@tiny
def test_medgemma_cell_with_tiny_gemma(notebook_env, fake_colab):
    path = os.path.join(ROOT, 'models', 'medgemma_1_5', 'starter.ipynb')

    def patch(i, cell, src, ns):
        if 'model' in tags(cell):
            src = src.replace("model_id = 'google/medgemma-1.5-4b-it'", f"model_id = '{TINY_GEMMA}'")
            return _no_colab(src.replace('max_new_tokens = 80', 'max_new_tokens = 4'))
        return src

    ns = _run_notebook(path, notebook_env.repo_dir, replace_model=False, patch=patch)
    assert ns['metrics']['result']['n'] > 0


@tiny
def test_qwen_pilot_with_tiny_qwen(notebook_env, fake_colab):
    """Pilotun model ve LoRA hücreleri küçük Qwen3-VL ile CPU'da (yalnız CPU'ya özgü ayarlar değiştirilir)."""

    def patch(i, cell, src, ns):
        if 'torch.cuda.get_device_properties' in src:  # GPU seçimi hücresi
            src = src.replace('gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1e9', 'gpu_gb = 0.0')
            src = src.replace(
                "MODEL_ID = 'Qwen/Qwen3-VL-8B-Instruct' if gpu_gb >= 22 else 'Qwen/Qwen3-VL-4B-Instruct'",
                f"MODEL_ID = '{TINY_QWEN}'",
            )
            src = src.replace('USE_4BIT = gpu_gb < 39', 'USE_4BIT = False')
        src = src.replace('torch.cuda.is_bf16_supported()', 'False')
        src = src.replace('fp16=not bf16_ok', 'fp16=False').replace(
            'dataloader_num_workers=2', 'dataloader_num_workers=0'
        )
        src = src.replace('EPOCHS = 2', 'EPOCHS = 1').replace('max_new_tokens = 80', 'max_new_tokens = 4')
        return _no_colab(src)

    ns = _run_notebook(PILOT_NB, notebook_env.repo_dir, replace_model=False, patch=patch)
    assert ns['zero_shot']['result']['n'] > 0 and ns['tuned']['result']['n'] > 0
    assert ns['tuned']['config']['adapter'].endswith('adapter')
    assert os.path.exists(os.path.join(ns['ADAPTER_DIR'], 'adapter_model.safetensors'))


@tiny
def test_lingshu_notebook_with_tiny_qwen25(notebook_env, fake_colab):
    """Lingshu notebook'unun model ve LoRA hücreleri küçük Qwen2.5-VL ile CPU'da (yalnız CPU'ya özgü ayarlar değişir)."""

    def patch(i, cell, src, ns):
        src = src.replace("MODEL_ID = 'lingshu-medical-mllm/Lingshu-7B'", f"MODEL_ID = '{TINY_QWEN25}'")
        src = src.replace('gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1e9', 'gpu_gb = 0.0')
        src = src.replace('USE_4BIT = gpu_gb < 39', 'USE_4BIT = False')
        src = src.replace('torch.cuda.is_bf16_supported()', 'False')
        src = src.replace('fp16=not bf16_ok', 'fp16=False').replace(
            'dataloader_num_workers=2', 'dataloader_num_workers=0'
        )
        src = src.replace('EPOCHS = 2', 'EPOCHS = 1').replace('max_new_tokens = 80', 'max_new_tokens = 4')
        return _no_colab(src)

    ns = _run_notebook(LINGSHU_NB, notebook_env.repo_dir, replace_model=False, patch=patch)
    assert ns['zero_shot']['result']['n'] > 0 and ns['tuned']['result']['n'] > 0
    assert ns['zero_shot']['model'] == 'lingshu' and ns['zero_shot']['config']['model_id'] == TINY_QWEN25
    assert ns['tuned']['config']['adapter'].endswith('adapter')
    assert os.path.exists(os.path.join(ns['ADAPTER_DIR'], 'adapter_model.safetensors'))


def test_package_version_is_exposed():
    assert re.match(r'^\d+\.\d+\.\d+$', mrvqa.__version__)
