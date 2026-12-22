"""Zgodność aplikacji prezentacyjnej (JS) z Pythonem: presentation/selftest.mjs w node."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("node") is None, reason="brak node")
def test_js_matches_python():
    if not (ROOT / "presentation" / "data" / "testvectors.json").exists():
        pytest.skip("brak presentation/data (uruchom scripts/export_web.py)")
    r = subprocess.run(
        ["node", str(ROOT / "presentation" / "selftest.mjs")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert "selftest: OK" in r.stdout
