"""Measured grids (Nanonis: 1H-NbSe2, 1H-TaSe2; Createc: 1T-TaSe2) cleaned into symmetrized QPI maps.

The steps, in order, for the dI/dV map (LIX) at one bias:

1. Crop to the square ``crop`` region of odd size, so q = 0 is the centre that
   ``c6_symmetrize`` rotates about. NbSe2: the tip changes at y ~ 153 A, so only
   the square below is kept. 1H-TaSe2: the dI/dV contrast drops below y ~ 62 A
   (a tip change), so the 241 px square above it is kept.
2. Remove each scan line's offset (the mean over x at fixed y) and a plane.
   Slow-axis noise otherwise puts a streak on q_x = 0, which C6 symmetrization
   turns into six spokes.
3. Taper the extended ``defects`` to zero, with a Gaussian edge. NbSe2: one ~2 nm
   defect at (102, 97) A, whose bias-dependent contrast otherwise dominates
   q < 0.2 |G| (2026-10-14: it alone carries the non-dispersing small-q excess).
   1H-TaSe2: ~1 nm point defects, found as peaks (> 8 robust sigmas) of the
   bias-to-bias spread of dI/dV, radius = their half-maximum blob + 4 A (2026-10-15).
   Unmasked they make every map one static picture (maps 600 mV apart at
   r = 0.91, small-q band 2.5x the 0.3-0.9 |G| level); masked, 1.2x, and the maps
   disperse (r = 0.36 at 600 mV).
4. Hann window, |FFT|, and the q < Q_MASK peak set to the map's minimum.
5. Hexagon correction: the linear map M that sends the six Bragg peaks of the
   topography onto a perfect hexagon of the same mean |G| and orientation
   resamples the |FFT|. Exact for linear drift or calibration errors; the
   absolute scale is left as measured (NbSe2 a = 3.68 A, TaSe2 3.28 A, against
   about 3.44 and 3.43 A), so compare in units of the measured |G|, not 1/A.
6. Optionally ``c6_symmetrize`` (the project's c6sym branch).

``Grid.frame`` then puts a map into the frame of the simulated datasets: a reference
peak along +q_x, the window in units of its |G|.

The reference peaks are the atomic Bragg peaks of the topography for the 1H grids.
The 1T-TaSe2 Createc grids sample every ~2.9 A, so the atomic Bragg peaks lie beyond
the Nyquist limit (1.09 1/A); their reference is the six sqrt13 CDW peaks (0.573 1/A
in the TaSe2 model) of the bias-averaged dI/dV |FFT|, and their "|G|" is |Q_CDW|.

    grid = Grid.load("nbse2")
    q, S = grid.qpi(k, symmetrize=True)          # 1/A, on the cropped grid
    image = grid.frame(q, S, extent=0.9, size=64)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter

from .createc import read_specgrid
from .experiment import c6_symmetrize
from .nanonis import read_grid

REPO = Path(__file__).resolve().parents[2]
Q_MASK = 0.15                       # 1/A, radius of the masked q = 0 peak

# Per-grid settings: file, crop (odd square), defects as (x, y, radius) in A in the cropped frame;
# for the Createc grids also the dI/dV channel, no topography (the lattice comes from the dI/dV
# |FFT|), the q-range of the six reference (CDW) peaks and the q = 0 mask, all in nominal 1/A.
GRIDS = {
    "nbse2": dict(path=REPO / "data" / "nbse2_experiment" / "Grid Spectroscopy001.3ds",
                  crop=np.s_[:165, :165], defects=[(102.0, 97.0, 12.0)]),
    # 1T-TaSe2 monolayer, without its last, noisier scan rows. Defects: peaks of the
    # 95th percentile over biases of the CDW-notched |deviation| (> 6 robust sigmas; many are
    # strong at a few biases only, and pairs of them put fringes on the |FFT|). Monolayer: the tip
    # changed during two bands of scan rows (y ~ 60-110 and 195-215 A), leaving a streak next to
    # q_x = 0, hence destreak=1. Static peaks, present at 64-75 % of biases inside the model window:
    # three pairs at 0.33 and 0.50 |Q_CDW| (a superstructure, perhaps a moire of the
    # heterostructure; not folded CDW harmonics or Bragg peaks).
    "1ttase2_monolayer": dict(path=REPO / "data" / "1Ttase2_monolayer_experiment" / "1T_TaSe2_monolayer.specgrid",
                              crop=np.s_[:117, :117], channel="dI/dV", topography=None, peaks=(0.45, 0.75),
                              q_mask=0.06, destreak=1, static_radius=0.03,
                              static_peaks=[(-0.279, 0.056), (0.279, -0.056), (-0.186, -0.223), (0.186, 0.223),
                                            (0.0, -0.186), (0.0, 0.186)],
                              defects=[(17.3, 208.1, 9.9), (26.0, 199.5, 11.8), (66.5, 57.8, 7.3), (92.5, 78.1, 8.4),
                                       (95.4, 101.2, 13.9), (101.2, 92.5, 12.4), (112.7, 69.4, 8.4), (121.4, 80.9, 15.0),
                                       (121.4, 101.2, 15.0), (133.0, 80.9, 7.9), (190.8, 222.6, 7.9), (202.4, 72.3, 7.9),
                                       (208.1, 130.1, 9.7), (213.9, 147.4, 10.5), (222.6, 211.0, 10.3), (225.5, 133.0, 13.4),
                                       (225.5, 147.4, 15.0), (231.3, 199.5, 12.2), (242.8, 202.4, 8.7), (292.0, 49.1, 9.1),
                                       (306.4, 115.6, 15.0), (323.8, 107.0, 7.9)]),
}


def q_axis(n: int, pixel: float) -> np.ndarray:
    """fftshifted wave vectors, 1/A."""
    return np.fft.fftshift(2 * np.pi * np.fft.fftfreq(n, d=pixel))


def fourier(image: np.ndarray) -> np.ndarray:
    """|FFT| of the mean-free, Hann-windowed image, fftshifted."""
    image = image - image.mean()
    image = image * np.outer(np.hanning(image.shape[0]), np.hanning(image.shape[1]))
    return np.abs(np.fft.fftshift(np.fft.fft2(image)))


def plane_subtract(z: np.ndarray) -> np.ndarray:
    i, j = np.indices(z.shape)
    A = np.c_[i.ravel(), j.ravel(), np.ones(z.size)]
    return z - (A @ np.linalg.lstsq(A, z.ravel(), rcond=None)[0]).reshape(z.shape)


def bragg_peaks(F: np.ndarray, q: np.ndarray, qmin: float = 1.7, qmax: float = 2.5) -> np.ndarray:
    """The six strongest local maxima where the Bragg peaks of a ~ 3.4 A sit, (6, 2), by angle."""
    QX, QY = np.meshgrid(q, q, indexing="ij")
    R = np.hypot(QX, QY)
    ring = np.where((R > qmin) & (R < qmax), F, 0)
    peaks = (ring == maximum_filter(ring, size=7)) & (ring > 0)
    vectors = np.c_[QX[peaks], QY[peaks]][np.argsort(ring[peaks])[::-1][:6]]
    return vectors[np.argsort(np.arctan2(vectors[:, 1], vectors[:, 0]))]


def hexagon_angle(peaks: np.ndarray) -> float:
    """Mean orientation of six peaks, modulo 60 degrees (radians)."""
    return float(np.angle(np.mean(np.exp(6j * np.arctan2(peaks[:, 1], peaks[:, 0])))) / 6)


def hexagon_map(peaks: np.ndarray) -> np.ndarray:
    """2x2 M with M @ g ~ the perfect hexagon of the same mean |G| and mean orientation."""
    G = np.hypot(*peaks.T).mean()
    angles = np.arctan2(peaks[:, 1], peaks[:, 0])
    theta0 = hexagon_angle(peaks)
    target = theta0 + np.radians(60) * np.round((angles - theta0) / np.radians(60))
    ideal = G * np.c_[np.cos(target), np.sin(target)]
    return np.linalg.lstsq(peaks, ideal, rcond=None)[0].T


def unwarp(F: np.ndarray, q: np.ndarray, M: np.ndarray) -> np.ndarray:
    """F'(q) = F(M^-1 q): an |FFT| resampled on the corrected (hexagonal) q grid."""
    QX, QY = np.meshgrid(q, q, indexing="ij")
    source = np.linalg.solve(M, np.vstack([QX.ravel(), QY.ravel()]))
    index = (source - q[0]) / (q[1] - q[0])
    return map_coordinates(F, index, order=3, mode="constant", cval=np.median(F)).reshape(F.shape)


@dataclass
class Grid:
    """A measured grid with its crop and defects; arrays have the first axis along x."""

    path: Path
    crop: tuple
    defects: list = field(default_factory=list)
    channel: str = "LIX 1 omega (A)"
    topography: str | None = "Z (m)"
    peaks: tuple = (1.7, 2.5)          # 1/A, where the six reference peaks are searched
    q_mask: float = Q_MASK
    normalize: bool = False            # divide each spectrum by its median over bias (setpoint effect)
    destreak: int = 0                  # half-width (FFT px) of the q_x ~ 0 streak replaced by its neighbours
    static_peaks: list = field(default_factory=list)   # (qx, qy) 1/A of non-dispersing peaks to remove
    static_radius: float = 0.03        # 1/A

    @classmethod
    def load(cls, name: str) -> "Grid":
        return cls(**GRIDS[name])

    @cached_property
    def raw(self):
        return read_specgrid(self.path) if Path(self.path).suffix == ".specgrid" else read_grid(self.path)

    @property
    def bias(self) -> np.ndarray:
        return self.raw.bias

    @property
    def pixel(self) -> float:
        return self.raw.pixel_angstrom[0]

    @cached_property
    def didv(self) -> np.ndarray:
        """The dI/dV channel on the crop: (n, n, points); with ``normalize``, each spectrum over
        its median, as in the experimentalists' 1T-TaSe2 analysis (removes the setpoint effect)."""
        d = self.raw.channels[self.channel][self.crop]
        return d / np.median(d, axis=2, keepdims=True) if self.normalize else d

    @cached_property
    def weight(self) -> np.ndarray:
        """1 away from the defects, 0 inside them, with a 2 px Gaussian edge."""
        n = self.didv.shape[0]
        x, y = np.meshgrid(np.arange(n) * self.pixel, np.arange(n) * self.pixel, indexing="ij")
        inside = np.zeros((n, n), bool)
        for x0, y0, radius in self.defects:
            inside |= np.hypot(x - x0, y - y0) <= radius
        return 1 - np.clip(gaussian_filter(inside.astype(float), 2.0) * 2, 0, 1)

    @cached_property
    def lattice(self) -> dict:
        """The six reference vectors, mean |G| (1/A), orientation (deg), M: from the topography,
        or, without one, from the |FFT| of the line-cleaned dI/dV maps averaged over bias."""
        if self.topography is not None:
            z = plane_subtract(1e10 * self.raw.parameters[self.topography][self.crop])
            F = fourier(z)
        else:
            F = np.mean([fourier(plane_subtract(m - m.mean(axis=0, keepdims=True)))
                         for m in np.moveaxis(self.didv, -1, 0)], axis=0)
        peaks = bragg_peaks(F, q_axis(F.shape[0], self.pixel), *self.peaks)
        return dict(peaks=peaks, G=float(np.hypot(*peaks.T).mean()),
                    angle=float(np.degrees(hexagon_angle(peaks))), M=hexagon_map(peaks))

    def qpi(self, k: int, symmetrize: bool = True, defects: bool = True):
        """(q in 1/A, cleaned |FFT| at bias index k): steps 2-5, and 6 if ``symmetrize``."""
        m = self.didv[..., k]
        m = plane_subtract(m - m.mean(axis=0, keepdims=True))
        if defects and self.defects:
            w = self.weight
            m = (m - (m * w).sum() / w.sum()) * w
        q = q_axis(m.shape[0], self.pixel)
        F = fourier(m)
        if self.destreak:
            # scan rows that changed with the tip leave a streak along q_y at small q_x, next
            # to the q_x = 0 line the line-offset step removes: interpolate across it
            c, w = len(q) // 2, self.destreak
            left, right = F[c - w - 1], F[c + w + 1]
            for i, col in enumerate(range(c - w, c + w + 1), 1):
                F[col] = left + (right - left) * i / (2 * w + 2)
        QX, QY = np.meshgrid(q, q, indexing="ij")
        for px, py in self.static_peaks:
            # a peak present at most biases (superstructure, folded Bragg peak): the median of a ring
            d = np.hypot(QX - px, QY - py)
            F[d < self.static_radius] = np.median(F[(d >= self.static_radius) & (d < 2 * self.static_radius)])
        F[np.hypot(QX, QY) < self.q_mask] = F[np.hypot(QX, QY) >= self.q_mask].min()
        F = unwarp(F, q, self.lattice["M"])
        return q, (c6_symmetrize(F) if symmetrize else F)

    def frame(self, q: np.ndarray, S: np.ndarray, extent: float = 0.9, size: int = 64) -> np.ndarray:
        """S on the dataset frame: +/-extent |G|, size x size, a Bragg peak along +q_x."""
        axis = np.linspace(-extent, extent, size)
        tx, ty = np.meshgrid(axis, axis, indexing="ij")
        angle = np.radians(self.lattice["angle"])
        qx = self.lattice["G"] * (np.cos(angle) * tx - np.sin(angle) * ty)
        qy = self.lattice["G"] * (np.sin(angle) * tx + np.cos(angle) * ty)
        index = np.stack([(qx - q[0]) / (q[1] - q[0]), (qy - q[0]) / (q[1] - q[0])])
        return map_coordinates(S, index, order=1, mode="nearest")
