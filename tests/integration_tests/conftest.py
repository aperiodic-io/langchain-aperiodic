"""Integration tests call the live Aperiodic API.

They need no secret: the data tools run in preview mode against the public
sample (Binance BTC-USDT perpetual, 5m bars, May 2025), and symbol search reads
the public coverage listing. Tests marked ``requires_key`` also run when
``APERIODIC_API_KEY`` is set. Deselect all of them offline with
``-m "not integration"``.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

HERE = Path(__file__).parent


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    has_key = bool(os.environ.get("APERIODIC_API_KEY"))
    skip = pytest.mark.skip(reason="APERIODIC_API_KEY is not set")
    for item in items:
        # This hook sees every collected test, not only the ones in this folder.
        if HERE not in item.path.parents or "compile" in item.keywords:
            continue
        item.add_marker(pytest.mark.integration)
        if "requires_key" in item.keywords and not has_key:
            item.add_marker(skip)
