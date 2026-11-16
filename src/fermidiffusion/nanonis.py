"""Nanonis grid spectroscopy files (.3ds): header, sweep and per-pixel spectra.

A .3ds file is an ASCII header ending in ``:HEADER_END:`` followed, for each
pixel in scan order (x fastest), by the parameters (sweep start, sweep end,
then the experiment parameters) and every channel's sweep, all big-endian
float32. Arrays are returned with the first axis along x, the project's
display convention (see scripts/paper/style.py).

    grid = read_grid("data/nbse2_experiment/Grid Spectroscopy001.3ds")
    grid.channels["LIX 1 omega (A)"]     # (nx, ny, points) dI/dV
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HEADER_END = b":HEADER_END:"


@dataclass
class Grid:
    path: Path
    header: dict[str, str]
    bias: np.ndarray                 # (points,) V, in sweep order
    parameters: dict[str, np.ndarray]  # name -> (nx, ny)
    channels: dict[str, np.ndarray]    # name -> (nx, ny, points)
    center_nm: tuple[float, float]
    size_nm: tuple[float, float]
    angle_deg: float

    @property
    def shape(self) -> tuple[int, int]:
        return next(iter(self.parameters.values())).shape

    @property
    def pixel_angstrom(self) -> tuple[float, float]:
        nx, ny = self.shape
        return 10.0 * self.size_nm[0] / nx, 10.0 * self.size_nm[1] / ny


def parse_header(text: str) -> dict[str, str]:
    header = {}
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        if sep:
            header[key.strip()] = value.strip().strip('"')
    return header


def read_grid(path) -> Grid:
    path = Path(path)
    raw = path.read_bytes()
    end = raw.index(HEADER_END) + len(HEADER_END)
    header = parse_header(raw[:end].decode("latin-1"))
    body = raw[end:].lstrip(b"\r\n")

    nx, ny = map(int, re.fullmatch(r"(\d+) x (\d+)", header["Grid dim"]).groups())
    points = int(header["Points"])
    names = (header["Fixed parameters"].split(";")
             + header["Experiment parameters"].split(";"))
    if len(names) != int(header["# Parameters (4 byte)"]):
        raise ValueError(f"{path.name}: parameter names do not match their count")
    channels = header["Channels"].split(";")

    record = len(names) + len(channels) * points
    data = np.frombuffer(body, dtype=">f4")
    if data.size != nx * ny * record:
        raise ValueError(f"{path.name}: {data.size} values, expected {nx * ny * record} "
                         "(incomplete grid?)")
    data = data.reshape(ny, nx, record).swapaxes(0, 1).astype(np.float64)

    start, stop = data[..., 0], data[..., 1]
    if np.ptp(start) or np.ptp(stop):
        raise ValueError(f"{path.name}: the sweep differs between pixels")
    settings = [float(v) for v in header["Grid settings"].split(";")]
    sweeps = data[..., len(names):].reshape(nx, ny, len(channels), points)
    return Grid(
        path=path,
        header=header,
        bias=np.linspace(start.flat[0], stop.flat[0], points),
        parameters={name: data[..., i] for i, name in enumerate(names)},
        channels={name: sweeps[:, :, i] for i, name in enumerate(channels)},
        center_nm=(1e9 * settings[0], 1e9 * settings[1]),
        size_nm=(1e9 * settings[2], 1e9 * settings[3]),
        angle_deg=settings[4],
    )
