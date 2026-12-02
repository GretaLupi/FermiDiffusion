"""Appendix figure: plain Fermi surface of monolayer 1H-NbSe2 against the one a
tunnel junction sees, read from the saved Elk export (no Elk run needed).

Reproduces the two-panel plot of the notebook with the same settings
(54x54 mesh, broadening 0.003 Ha, planes 3.5 A from the outer Se).
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from elkpy.parsers.fermitunnel import parse_fermitunnel, compute_fermi_weight

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figA_nbse2_tunnelling.pdf")
B = 1 / 0.529177210903  # Bohr per Angstrom

data = parse_fermitunnel(os.path.join(HERE, "elk_run", "fermitunnel", "ELKPY_FERMITUNNEL.OUT"))
fs = compute_fermi_weight(data, broadening=0.003)
bare, weight = np.asarray(fs["bare"])[0], np.asarray(fs["weight"])[0]

avec = np.array([[6.504437320961901, 0.0, 0.0],
                 [-3.2522186604809495, 5.633007957276603, 0.0],
                 [0.0, 0.0, 34.015070243263864]])  # Bohr, from the run manifest
bvec = 2 * np.pi * np.linalg.inv(avec).T
G = np.array([n1 * bvec[0] + n2 * bvec[1] for n1 in (-1, 0, 1) for n2 in (-1, 0, 1)])
kc = np.asarray(data["kpoints_cartesian"])
cand = kc[:, None, :] + G[None]
kf = cand[np.arange(len(cand)), np.argmin(np.linalg.norm(cand, axis=2), axis=1)] * B

a = avec[0, 0] / B  # Angstrom
kK = 4 * np.pi / (3 * a)
corner = np.deg2rad(np.arange(0, 361, 60))

# share of the signal in the K pockets (closer to a zone corner than to Gamma)
corners = kK * np.stack([np.cos(corner[:6]), np.sin(corner[:6])], axis=1)
dK = np.min(np.linalg.norm(kf[:, None, :2] - corners[None], axis=2), axis=1)
nearK = dK < np.linalg.norm(kf[:, :2], axis=1)
for name, v in (("plain", bare), ("junction", weight)):
    print(f"{name:9s} K share {100 * v[nearK].sum() / v.sum():5.1f}%")

# square image of the extended zone, |kx|,|ky| <= 0.6|G| as the Fermi-surface
# images of the paper, by periodic bilinear interpolation of the k-mesh
kl = np.asarray(data["kpoints"])[:, :2]
n1, n2 = data["grid"][0], data["grid"][1]
idx = np.rint(np.mod(kl, 1.0) * [n1, n2]).astype(int) % [n1, n2]


def on_grid(v):
    g = np.zeros((n1, n2))
    g[idx[:, 0], idx[:, 1]] = v
    return g


Gmag = np.linalg.norm(bvec[0][:2]) * B  # 1/Angstrom
NPIX = 300
ax1d = np.linspace(-0.6 * Gmag, 0.6 * Gmag, NPIX)
KX, KY = np.meshgrid(ax1d, ax1d)
# fractional coordinates of each pixel: k = f1 b1 + f2 b2
bmat = np.array([bvec[0][:2], bvec[1][:2]]).T * B
f = np.linalg.solve(bmat, np.stack([KX.ravel(), KY.ravel()]))
u, w = np.mod(f[0], 1) * n1, np.mod(f[1], 1) * n2
i0, j0 = np.floor(u).astype(int), np.floor(w).astype(int)
du, dw = u - i0, w - j0


def image(v):
    g = on_grid(v)
    i1, j1 = (i0 + 1) % n1, (j0 + 1) % n2
    a0, b0 = i0 % n1, j0 % n2
    val = (g[a0, b0] * (1 - du) * (1 - dw) + g[i1, b0] * du * (1 - dw)
           + g[a0, j1] * (1 - du) * dw + g[i1, j1] * du * dw)
    return val.reshape(NPIX, NPIX)


fig = plt.figure(figsize=(3.4, 3.85))
gs = fig.add_gridspec(3, 2, height_ratios=[0.78, 1.0, 0.05], hspace=0.10, wspace=0.08,
                      left=0.02, right=0.98, top=0.99, bottom=0.10)
ax = fig.add_subplot(gs[0, :])
ax.set_anchor("C")
img = plt.imread(os.path.join(HERE, "schematic", "junction.png"))
rows = np.where(img[..., 3].max(axis=1) > 0.02)[0]
cols = np.where(img[..., 3].max(axis=0) > 0.02)[0]
img = img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
ax.imshow(img)
ax.axis("off")
ax.text(-0.02, 0.98, "(a)", transform=ax.transAxes, va="top", fontsize=9, fontweight="bold")
ax.text(0.02, 0.80, "tip plane", transform=ax.transAxes, fontsize=8, color="#2c6aa6")
ax.text(0.02, 0.15, "exit plane", transform=ax.transAxes, fontsize=8, color="#b5533f")
ax.annotate(r"1H-NbSe$_2$", xy=(0.21, 0.40), xytext=(-0.02, 0.29), xycoords="axes fraction",
            fontsize=8, arrowprops=dict(arrowstyle="-", color="0.3", lw=0.7))
labels = (r"$A(\mathbf{k},E_F)$ (arb. units)", r"$W(\mathbf{k},E_F)$ (arb. units)")
for col, v, lab in ((0, bare, "(b)"), (1, weight, "(c)")):
    ax = fig.add_subplot(gs[1, col])
    im = image(v)
    print(f"{lab} max/p99.5 = {im.max() / np.percentile(im, 99.5):.2f}")
    h = ax.imshow(im / im.max(), origin="lower", cmap="magma", vmin=0, vmax=1,
                  extent=[ax1d[0], ax1d[-1], ax1d[0], ax1d[-1]], interpolation="bilinear")
    ax.set_xticks([]); ax.set_yticks([])
    ax.text(0.03, 0.97, lab, transform=ax.transAxes, va="top", color="w",
            fontsize=9, fontweight="bold")
    cax = fig.add_subplot(gs[2, col])
    cb = fig.colorbar(h, cax=cax, orientation="horizontal", ticks=[0, 1])
    cb.ax.set_xticklabels(["0", "max"])
    tl = cb.ax.get_xticklabels()
    tl[0].set_ha("left"); tl[1].set_ha("right")
    cb.ax.tick_params(labelsize=7, length=2)
    cb.set_label(labels[col], fontsize=8, labelpad=1)
fig.savefig(OUT, dpi=400)
fig.savefig(os.path.join(HERE, "figA_nbse2_tunnelling.png"), dpi=200)
print("saved", os.path.normpath(OUT))
