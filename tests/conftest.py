"""Ortak test fikstürleri. Testler gerçek veri ve GPU olmadan, sentetik veriyle çalışır."""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from _synth import SyntheticProject, build_project  # noqa: E402

from mrvqa import Paths  # noqa: E402


@pytest.fixture(scope='session')
def project(tmp_path_factory: pytest.TempPathFactory) -> SyntheticProject:
    """Oturum boyunca paylaşılan sentetik proje (salt okunur kullan; yazan testler `fresh_paths` alsın)."""
    return build_project(str(tmp_path_factory.mktemp('proje')))


@pytest.fixture
def fresh_paths(project: SyntheticProject, tmp_path) -> Paths:
    """Aynı veri, ama her teste ayrı önbellek ve koşu klasörü."""
    return Paths(
        drive_root=project.drive,
        cache_dir=str(tmp_path / 'cache'),
        runs_dir=str(tmp_path / 'runs'),
    ).check()
