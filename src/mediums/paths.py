"""Repository-local paths used by medium and exchange-evidence backends."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_ROOT = PROJECT_ROOT / "cache"
DATA_ROOT = PROJECT_ROOT / "data"
MEDIUMS_ROOT = PROJECT_ROOT / "mediums"
