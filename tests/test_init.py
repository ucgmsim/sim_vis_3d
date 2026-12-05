"""The entry point imports the CLI only when it runs."""

import sys
import types

import pytest

import sim_vis_3d


def test_main_runs_cli_app(monkeypatch: pytest.MonkeyPatch) -> None:
    """main() imports sim_vis_3d.cli lazily and calls its app."""
    calls = []
    fake = types.SimpleNamespace(app=lambda: calls.append("app"))
    monkeypatch.setitem(sys.modules, "sim_vis_3d.cli", fake)
    sim_vis_3d.main()
    assert calls == ["app"]
