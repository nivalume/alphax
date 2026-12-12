"""The runnable examples still run."""

import runpy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[3]


def test_sweep_example_runs(capsys):
    runpy.run_path(ROOT / "examples/sweep.py", run_name="__main__")
    assert "best:" in capsys.readouterr().out


def test_jarvis_catalog_example_runs_offline_and_rereads_a_catalog(tmp_path, monkeypatch, capsys):
    pytest.importorskip("jarvis.sdk")
    example = runpy.run_path(ROOT / "examples/jarvis_catalog.py")
    symbols = ["BTCUSDT.BINANCE", "ETHUSDT.BINANCE"]

    monkeypatch.setattr(sys, "argv", ["jarvis_catalog.py"])
    example["main"]()
    offline = capsys.readouterr().out
    assert "400 1-DAY-LAST bars x 2 symbols" in offline and "best:" in offline

    example["write_synthetic"](tmp_path, symbols)
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    monkeypatch.setattr(sys, "argv", ["jarvis_catalog.py", "--catalog", str(tmp_path)])
    example["main"]()
    # Reading the catalog writes nothing, and the same bars give the same sweep.
    assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before
    assert capsys.readouterr().out.splitlines()[:2] == offline.splitlines()[:2]
