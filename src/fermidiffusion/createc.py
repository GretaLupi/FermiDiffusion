"""Createc spectroscopy grids (.specgrid) and images (.dat).

The .specgrid layout follows the experimentalists' MATLAB reader (ReadSpecGrid.m):
a 1024-byte header of little-endian int32 (one int64) fields, then ``vertpoints``
rows of three float32 (bias in mV, feedback height, unused), then one spectrum per
grid point with x fastest, each ``vertpoints`` rows of ``specgridchan`` float32
(the channels of one bias point together). The channels are the set bits of
``specgridchannelselectval`` in increasing order: bit 0 is the current, bit 1 the
lock-in dI/dV (checked: r = 0.998 with the numerical derivative of the current);
bit 20, where present, stays constant along each spectrum and is the tip height.

The header holds no length unit: the grid step is ``specgriddx`` image pixels of
``dx`` DAC units, converted with ``dac_to_angstrom`` (default: the 2025 setup,
0.009447 A per DAC unit from a .dat header of the same instrument, Length x
199.5288 A over 128 x 165 DAC units). Treat it as nominal and calibrate on lattice
peaks, as grids.py does. Arrays have the first axis along x; the experimentalists'
analysis additionally flips y for display, which only mirrors the maps.

    grid = read_specgrid("data/1Ttase2_monolayer_experiment/1T_TaSe2_monolayer.specgrid")
    grid.channels["dI/dV"]      # (nx, ny, points), bias in grid.bias (V), settling points dropped
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np

from .nanonis import Grid

HEADER_BYTES = 1024
DAC_TO_ANGSTROM = 199.5288 / (128 * 165)
FIELDS = ("version", "nx", "ny", "dx", "dy", "specxgrid", "specygrid", "vertpoints", "vertmandelay",
          "vertmangain", "biasvoltage", "tunnelcurrent", "imagedatasize", "specgriddatasize", "specgridchan",
          "specgridchannelselectval", "specgriddatasize64", "xstart", "xend", "ystart", "yend",
          "specgridchannelselectval2", "specgridnx", "specgridny", "specgriddx", "specgriddy",
          "specgridcenterx", "specgridcentery")
CHANNEL_NAMES = {0: "I", 1: "dI/dV", 20: "Z"}


def read_header(raw: bytes) -> dict:
    words = np.frombuffer(raw[:HEADER_BYTES], dtype="<i4")
    floats = np.frombuffer(raw[:HEADER_BYTES], dtype="<f4")
    header, i = {}, 0
    for name in FIELDS:
        if name in ("biasvoltage", "tunnelcurrent"):
            header[name] = float(floats[i])
        elif name == "specgriddatasize64":
            header[name] = int(np.frombuffer(raw[4 * i:4 * i + 8], dtype="<i8")[0])
            i += 1
        else:
            header[name] = int(words[i])
        i += 1
    return header


def read_specgrid(path, dac_to_angstrom: float = DAC_TO_ANGSTROM) -> Grid:
    path = Path(path)
    raw = path.read_bytes()
    h = read_header(raw)
    points, nch, nx, ny = h["vertpoints"], h["specgridchan"], h["xend"], h["yend"]
    table = np.frombuffer(raw, dtype="<f4", count=3 * points, offset=HEADER_BYTES).reshape(points, 3)
    start = HEADER_BYTES + 12 * points
    data = np.frombuffer(raw, dtype="<f4", offset=start)
    if data.size != nx * ny * points * nch:
        raise ValueError(f"{path.name}: {data.size} values, expected {nx * ny * points * nch} (incomplete grid?)")
    data = data.reshape(ny, nx, points, nch).swapaxes(0, 1).astype(np.float64)

    bias_mV = table[:, 0].astype(float)
    settle = int(np.argmax(bias_mV != bias_mV[0])) - 1       # the ramp starts at the last held point
    bits = [b for b in range(32) if h["specgridchannelselectval"] >> b & 1]
    if len(bits) != nch:
        raise ValueError(f"{path.name}: channel mask {h['specgridchannelselectval']} has {len(bits)} bits, "
                         f"but {nch} channels are stored")
    channels = {CHANNEL_NAMES.get(b, f"bit{b}"): data[:, :, settle:, k] for k, b in enumerate(bits)}
    parameters = {"Z": channels.pop("Z").mean(axis=2)} if "Z" in channels else {"X index": np.zeros((nx, ny))}
    step = h["specgriddx"] * h["dx"] * dac_to_angstrom / 10.0     # nm
    return Grid(path=path, header={k: str(v) for k, v in h.items()}, bias=1e-3 * bias_mV[settle:],
                parameters=parameters, channels=channels, center_nm=(0.0, 0.0),
                size_nm=(nx * step, ny * h["specgriddy"] * h["dy"] * dac_to_angstrom / 10.0), angle_deg=0.0)


def read_dat(path) -> tuple[dict, np.ndarray]:
    """(header, images (channels, ny, nx)) of a Createc .dat image: a text header in the
    first 16384 bytes, then zlib-compressed float32 channel images (a leading value and
    any trailing values beyond the channels are dropped)."""
    raw = Path(path).read_bytes()
    header = {}
    for line in raw[:16384].decode("latin-1").splitlines():
        key, sep, value = line.partition("=")
        if sep:
            header[key.split("/")[-1].strip()] = value.strip()
    values = np.frombuffer(zlib.decompress(raw[16384:]), dtype="<f4")
    nx, ny, nch = int(header["Num.X"]), int(header["Num.Y"]), int(header["Channels"])
    return header, values[1:1 + nch * nx * ny].reshape(nch, ny, nx).astype(np.float64)
