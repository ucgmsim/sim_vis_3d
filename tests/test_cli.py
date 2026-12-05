"""The ``sim-vis-3d`` typer CLI: prepare, info, verify, schema and golden."""

import json
from pathlib import Path

import fake_sw4
import h5py
import pytest
from typer.testing import CliRunner

from sim_vis_3d.cli import app

runner = CliRunner()


@pytest.fixture(scope="module")
def cli_store(
    fake_case: fake_sw4.FakeCase, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """The fake case converted through the CLI."""
    out = tmp_path_factory.mktemp("cli") / "case.svs.h5"
    result = runner.invoke(
        app,
        [
            "prepare",
            str(fake_case.input_path),
            "--ssi",
            str(fake_case.ssi_path),
            "-o",
            str(out),
            "--workers",
            "1",
        ],
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["output"] == str(out)
    return out


def test_prepare_refuses_existing(
    cli_store: Path, fake_case: fake_sw4.FakeCase
) -> None:
    """An existing store without --overwrite exits 2; a bad preset too."""
    args = ["prepare", str(fake_case.input_path), "--ssi", str(fake_case.ssi_path)]
    result = runner.invoke(app, [*args, "-o", str(cli_store), "--workers", "1"])
    assert result.exit_code == 2
    result = runner.invoke(app, [*args, "-o", "x.svs.h5", "--preset", "huge"])
    assert result.exit_code == 2
    assert "--preset" in result.output


def test_info(cli_store: Path) -> None:
    """Info prints the grid, levels and companding, as text or JSON."""
    result = runner.invoke(app, ["info", str(cli_store), "--json"])
    assert result.exit_code == 0, result.output
    record = json.loads(result.stdout)
    assert record["format_version"] == 3
    assert [g["grid"] for g in record["grids"]] == [0]
    assert record["grid"]["shape"] == [40, 36, 20]
    assert record["fields"] == ["mag"]
    assert record["companding"]["vref"] > 0
    assert "/grids" in record["bytes_by_group"]
    text = runner.invoke(app, ["info", str(cli_store)])
    assert text.exit_code == 0 and "compand" in text.stdout


def test_verify(cli_store: Path, tmp_path: Path) -> None:
    """Verify passes a good store and exits 1 on a broken one, 2 on a non-store."""
    assert runner.invoke(app, ["verify", str(cli_store)]).exit_code == 0
    broken = tmp_path / "b.svs.h5"
    broken.write_bytes(cli_store.read_bytes())
    with h5py.File(broken, "r+") as file:
        del file.attrs["h_m"]
    assert runner.invoke(app, ["verify", str(broken)]).exit_code == 1
    bad = tmp_path / "x.svs.h5"
    bad.write_text("no")
    assert runner.invoke(app, ["info", str(bad)]).exit_code == 2


def test_schema_and_golden(tmp_path: Path) -> None:
    """Write then check; a stale file fails the check."""
    path = tmp_path / "s.json"
    assert runner.invoke(app, ["schema", "--path", str(path)]).exit_code == 0
    assert runner.invoke(app, ["schema", "--check", "--path", str(path)]).exit_code == 0
    path.write_text("{}\n")
    assert runner.invoke(app, ["schema", "--check", "--path", str(path)]).exit_code == 1
    assert runner.invoke(app, ["schema", "--check"]).exit_code == 0
    out = tmp_path / "golden"
    assert runner.invoke(app, ["golden", "--out", str(out)]).exit_code == 0
    assert runner.invoke(app, ["golden", "--check", "--out", str(out)]).exit_code == 0
    (out / "companding.json").write_text("{}")
    assert runner.invoke(app, ["golden", "--check", "--out", str(out)]).exit_code != 0
