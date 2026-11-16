import numpy as np
import pytest

from fermidiffusion.nanonis import read_grid


def write_grid(path, values, nx=3, ny=2, points=4, truncate=0):
    header = (
        f'Grid dim="{nx} x {ny}"\r\n'
        "Grid settings=1.0E-9;2.0E-9;3.0E-9;2.0E-9;3.0E+1\r\n"
        'Fixed parameters="Sweep Start;Sweep End"\r\n'
        'Experiment parameters="X (m);Z (m)"\r\n'
        "# Parameters (4 byte)=4\r\n"
        f"Points={points}\r\n"
        'Channels="Current (A);LIX 1 omega (A)"\r\n'
        ":HEADER_END:\r\n"
    )
    body = values.astype(">f4").tobytes()
    path.write_bytes(header.encode("latin-1") + body[:len(body) - truncate])


def test_read_grid_layout(tmp_path):
    nx, ny, points = 3, 2, 4
    records = []
    for iy in range(ny):            # Nanonis order: x fastest
        for ix in range(nx):
            current = 100 * ix + 10 * iy + np.arange(points)
            records.append(np.concatenate([[0.4, -0.05, ix, iy], current, -current]))
    write_grid(tmp_path / "g.3ds", np.array(records))

    grid = read_grid(tmp_path / "g.3ds")
    assert grid.shape == (nx, ny)
    assert np.allclose(grid.bias, np.linspace(0.4, -0.05, points))
    assert np.array_equal(grid.parameters["X (m)"][:, 0], np.arange(nx))
    assert np.array_equal(grid.parameters["Z (m)"][0, :], np.arange(ny))
    assert np.array_equal(grid.channels["Current (A)"][2, 1], 210 + np.arange(points))
    assert np.array_equal(grid.channels["LIX 1 omega (A)"], -grid.channels["Current (A)"])
    assert grid.size_nm == pytest.approx((3.0, 2.0))
    assert grid.angle_deg == 30.0


def test_read_grid_rejects_incomplete_files(tmp_path):
    write_grid(tmp_path / "g.3ds", np.zeros(6 * 12), truncate=4)
    with pytest.raises(ValueError, match="incomplete"):
        read_grid(tmp_path / "g.3ds")
