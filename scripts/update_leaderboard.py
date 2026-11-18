"""models/*/results/*/metrics.json dosyalarından results/LEADERBOARD.md tablosunu üretir.

Çalıştırma (repo kökünde): python scripts/update_leaderboard.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mrvqa.leaderboard import main  # noqa: E402

if __name__ == '__main__':
    main(ROOT)
