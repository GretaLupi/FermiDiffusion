import numpy as np
import pytest

from fermidiffusion.createc import FIELDS, HEADER_BYTES, read_specgrid


def write_specgrid(path, nx=3, ny=2, points=5, settle=2, mask=0b11 | (1 << 20), truncate=0):
    words = dict(version=4400, nx=64, ny=64, dx=150, dy=150, vertpoints=points + settle, specgridchan=3,
                 specgridchannelselectval=mask, xstart=1, xend=nx, ystart=1, yend=ny, specgriddx=2, specgriddy=2)
    header = np.zeros(HEADER_BYTES // 4, dtype="<i4")
    i = 0
    for name in FIELDS:
        if name in ("biasvoltage", "tunnelcurrent"):
            header[i:i + 1] = np.array([700.0], dtype="<f4").view("<i4")
        elif name != "specgriddatasize64":
            header[i] = words.get(name, 0)
        i += 2 if name == "specgriddatasize64" else 1
    bias = np.concatenate([[700.0] * settle, np.linspace(700.0, -700.0, points)])
    table = np.stack([bias, np.zeros_like(bias), np.zeros_like(bias)], axis=1).astype("<f4")
    spectra = []
    for iy in range(ny):                     # x fastest
        for ix in range(nx):
            current = 100 * ix + 10 * iy + bias / 1000
            spectra.append(np.stack([current, -current, np.full_like(bias, 7.0 * ix + iy)], axis=1))
    body = np.array(spectra, dtype="<f4").tobytes()
    path.write_bytes(header.tobytes() + table.tobytes() + body[:len(body) - truncate])


def test_read_specgrid_layout(tmp_path):
    write_specgrid(tmp_path / "g.specgrid")
    grid = read_specgrid(tmp_path / "g.specgrid", dac_to_angstrom=0.01)
    assert grid.shape == (3, 2)
    assert np.allclose(grid.bias, np.linspace(0.7, -0.7, 5))          # settling points dropped, V
    assert np.allclose(grid.channels["I"][2, 1], 210 + np.linspace(0.7, -0.7, 5))
    assert np.array_equal(grid.channels["dI/dV"], -grid.channels["I"])
    assert np.allclose(grid.parameters["Z"], 7.0 * np.arange(3)[:, None] + np.arange(2)[None, :])
    assert grid.pixel_angstrom == pytest.approx((2 * 150 * 0.01, 2 * 150 * 0.01))


def test_read_specgrid_rejects_incomplete_files(tmp_path):
    write_specgrid(tmp_path / "g.specgrid", truncate=4)
    with pytest.raises(ValueError, match="incomplete"):
        read_specgrid(tmp_path / "g.specgrid")
