"""`sim_vis_3d.sw4.receivers` reads SW4's USGS text receivers."""

from pathlib import Path

import analytic
import fake_sw4
import numpy as np
import pytest

from sim_vis_3d.sw4.receivers import read_usgs


def test_fake_receiver(fake_case: fake_sw4.FakeCase) -> None:
    """Every solver step from t = 0, in SW4's x, y, z components."""
    data = read_usgs(fake_case.receivers["RECB_disp"])
    assert data.shape == (analytic.N_STEPS + 1, 4)
    times = np.arange(analytic.N_STEPS + 1) * analytic.SOLVER_DT_S
    np.testing.assert_allclose(data[:, 0], times)
    x, y, z = analytic.node_xyz(*fake_sw4.RECEIVER_NODES["RECB_disp"])
    np.testing.assert_allclose(
        data[:, 1:], analytic.velocity(times, x, y, z), rtol=1e-14
    )


def test_geographic_components_are_refused(
    fake_case: fake_sw4.FakeCase, tmp_path: Path
) -> None:
    """``nsew=1`` files (east, north, up) cannot be turned back into x, y, z."""
    text = fake_case.receivers["RECA_disp"].read_text()
    text = text.replace("X displacement", "East-west displacement")
    text = text.replace("Y displacement", "North-sourth displacement")
    text = text.replace("Z displacement", "Up-down displacement")
    path = tmp_path / "enu.txt"
    path.write_text(text)
    with pytest.raises(ValueError, match="nsew=0"):
        read_usgs(path)


def test_wrong_column_count(fake_case: fake_sw4.FakeCase, tmp_path: Path) -> None:
    """Rows must hold time and three components."""
    lines = fake_case.receivers["RECA_disp"].read_text().splitlines()
    header = [line for line in lines if line.startswith("#")]
    path = tmp_path / "five.txt"
    path.write_text("\n".join([*header, "0 1 2 3 4", "1 1 2 3 4"]) + "\n")
    with pytest.raises(ValueError, match="5 columns"):
        read_usgs(path)


def test_real_receiver(real_output: Path) -> None:
    """The real ``GRIDC_disp`` holds 1001 steps of 0.025 s from t = 0."""
    data = read_usgs(real_output / "GRIDC_disp.txt")
    assert data.shape == (1001, 4)
    np.testing.assert_allclose(data[:, 0], np.arange(1001) * 0.025, atol=1e-9)
    assert 0.01 < np.abs(data[:, 1:]).max() < 1.0
