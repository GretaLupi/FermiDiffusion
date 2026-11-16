"""Sort sampled Fermi surfaces into topologies without defining the classes by hand.

A small convolutional VAE (8-dimensional latent space) is trained on the
simulated training Fermi surfaces, with the validation surfaces for early
stopping; no experimental data enter. Samples are represented by their latent
means, standardized and projected onto six principal components fitted on the
simulated surfaces. Gaussian mixtures with K = 1..4 are fitted; among the K
whose smallest cluster holds at least 5% of the samples and whose labels are
stable over ten refits (mean adjusted Rand index >= 0.8), the lowest BIC wins.
Clusters are numbered by the median radius of their Fermi surfaces.

    python -m fermidiffusion.topology train-vae --train train.npz --validation validation.npz --output vae.pt
    python -m fermidiffusion.topology cluster --posterior posterior.npz --vae vae.pt \
        --train train.npz --validation validation.npz --output-dir OUT
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SEED = 23
MAX_CLUSTERS = 4
N_COMPONENTS = 6
MIN_FRACTION = 0.05
MIN_STABILITY = 0.8


class ConvVAE(nn.Module):
    def __init__(self, latent_dim: int = 8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 4, 2, 1), nn.SiLU(), nn.Conv2d(16, 32, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.SiLU(), nn.Conv2d(64, 128, 4, 2, 1), nn.SiLU())
        self.to_mu = nn.Linear(128 * 4 * 4, latent_dim)
        self.to_logvar = nn.Linear(128 * 4 * 4, latent_dim)
        self.from_latent = nn.Linear(latent_dim, 128 * 4 * 4)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.SiLU(), nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.SiLU(), nn.ConvTranspose2d(16, 1, 4, 2, 1), nn.Tanh())

    def encode(self, x):
        hidden = self.encoder(x).flatten(1)
        return self.to_mu(hidden), self.to_logvar(hidden)

    def decode(self, z):
        return self.decoder(self.from_latent(z).view(-1, 128, 4, 4))

    def forward(self, x):
        mu, logvar = self.encode(x)
        return self.decode(mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)), mu, logvar


def scale(images: np.ndarray) -> np.ndarray:
    """Per-image min-max scaling to [-1, 1] in float32."""
    images = np.asarray(images, dtype=np.float32)
    flat = images.reshape(len(images), -1)
    lo, hi = flat.min(axis=1)[:, None, None], flat.max(axis=1)[:, None, None]
    return (2 * (images - lo) / (hi - lo + 1e-8) - 1).astype(np.float32)


def fermi_images(path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        return scale(np.log(data["fermi"].astype(np.float32)))


def train_vae(train_path, validation_path, output, latent_dim: int = 8, beta_kl: float = 1e-4,
              learning_rate: float = 2e-3, batch_size: int = 64, max_epochs: int = 50,
              patience: int = 8) -> dict:
    """Adam on MSE + beta_kl * KL; keeps the epoch with the lowest validation reconstruction error."""
    from torch.utils.data import DataLoader, TensorDataset

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, validation = fermi_images(train_path), fermi_images(validation_path)
    train_loader = DataLoader(TensorDataset(torch.from_numpy(train).unsqueeze(1)), batch_size=batch_size,
                              shuffle=True, generator=torch.Generator().manual_seed(SEED))
    validation_loader = DataLoader(TensorDataset(torch.from_numpy(validation).unsqueeze(1)),
                                   batch_size=batch_size, shuffle=False)
    model = ConvVAE(latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = {"train_reconstruction": [], "train_kl": [], "validation_reconstruction": []}
    best_state, best, best_epoch, stale = None, np.inf, None, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        terms = []
        for (batch,) in train_loader:
            batch = batch.to(device)
            reconstruction, mu, logvar = model(batch)
            recon = F.mse_loss(reconstruction, batch)
            kl = -0.5 * torch.mean(torch.sum(1 + logvar - mu.square() - logvar.exp(), dim=1))
            optimizer.zero_grad()
            (recon + beta_kl * kl).backward()
            optimizer.step()
            terms.append((recon.item(), kl.item()))
        model.eval()
        with torch.no_grad():
            current = float(np.mean([F.mse_loss(model.decode(model.encode(b.to(device))[0]), b.to(device)).item()
                                     for (b,) in validation_loader]))
        history["train_reconstruction"].append(float(np.mean([t[0] for t in terms])))
        history["train_kl"].append(float(np.mean([t[1] for t in terms])))
        history["validation_reconstruction"].append(current)
        print(f"epoch {epoch:02d}: train={history['train_reconstruction'][-1]:.6f}, val={current:.6f}", flush=True)
        if current < best:
            best, best_epoch, best_state, stale = current, epoch, deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= patience:
                break
    record = {"latent_dim": latent_dim, "beta_kl": beta_kl, "best_epoch": best_epoch,
              "best_validation_reconstruction": best, "history": history}
    torch.save({"model_state": best_state, **record}, output)
    return record


def load_vae(path, device) -> tuple[ConvVAE, dict]:
    saved = torch.load(path, map_location=device, weights_only=False)
    model = ConvVAE(int(saved["latent_dim"])).to(device)
    model.load_state_dict(saved["model_state"])
    return model.eval(), saved


def encode(model: ConvVAE, images: np.ndarray, device, batch: int = 128) -> np.ndarray:
    with torch.no_grad():
        return np.concatenate([model.encode(torch.from_numpy(images[i:i + batch]).unsqueeze(1).to(device))[0]
                               .cpu().numpy() for i in range(0, len(images), batch)])


def ring_radius(images: np.ndarray) -> np.ndarray:
    """Radius (in units of the half-width) of the brightest ring of each image."""
    grid = np.linspace(-1, 1, images.shape[-1])
    x, y = np.meshgrid(grid, grid)
    r = np.sqrt(x * x + y * y)
    edges = np.linspace(0.12, 0.92, 65)
    profiles = np.stack([images[:, (r >= lo) & (r < hi)].mean(axis=1)
                         for lo, hi in zip(edges[:-1], edges[1:])], axis=1)
    return ((edges[:-1] + edges[1:]) / 2)[np.argmax(profiles, axis=1)]


def select_clusters(features: np.ndarray):
    """BIC, smallest-cluster fraction, stability and silhouette for K = 1..MAX_CLUSTERS."""
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    from sklearn.mixture import GaussianMixture

    subset = np.random.default_rng(SEED).choice(len(features), min(2000, len(features)), replace=False)
    rows, models = [], {}
    for k in range(1, MAX_CLUSTERS + 1):
        model = GaussianMixture(k, covariance_type="full", n_init=10, random_state=SEED).fit(features)
        labels = model.predict(features)
        stability = [adjusted_rand_score(labels, GaussianMixture(k, covariance_type="full", n_init=3,
                                                                  random_state=seed).fit(features).predict(features))
                     for seed in range(SEED + 1, SEED + 11)]
        rows.append({"k": k, "bic": float(model.bic(features)),
                     "smallest_fraction": float(np.bincount(labels, minlength=k).min() / len(labels)),
                     "stability_ari_mean": float(np.mean(stability)),
                     "silhouette": None if k == 1 else float(silhouette_score(features[subset], labels[subset]))})
        models[k] = model
    valid = [r for r in rows if r["smallest_fraction"] >= MIN_FRACTION and r["stability_ari_mean"] >= MIN_STABILITY]
    return rows, models, int(min(valid or rows, key=lambda r: r["bic"])["k"])


def training_distance(train_qpi: np.ndarray, qpi: np.ndarray) -> np.ndarray:
    """Percentile of each map's nearest-training-map distance among the
    training maps' own nearest-neighbour distances (standardized pixels,
    first 24 principal components)."""
    from scipy.spatial.distance import cdist
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    train, maps = scale(train_qpi), scale(qpi)
    scaler = StandardScaler().fit(train.reshape(len(train), -1))
    pca = PCA(n_components=24, random_state=SEED).fit(scaler.transform(train.reshape(len(train), -1)))
    train_z = pca.transform(scaler.transform(train.reshape(len(train), -1)))
    maps_z = pca.transform(scaler.transform(maps.reshape(len(maps), -1)))
    nearest = cdist(maps_z, train_z).min(axis=1)
    own = cdist(train_z, train_z)
    np.fill_diagonal(own, np.inf)
    own = own.min(axis=1)
    return np.array([100 * np.mean(own <= d) for d in nearest])


def cluster(posterior_path, vae_path, train_path, validation_path, output_dir) -> dict:
    """Writes k_selection.csv, samples.csv (cluster and PCs per draw),
    populations.csv (per map), theory.csv (training surfaces by band quantile)
    and summary.json."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with np.load(posterior_path, allow_pickle=False) as data:
        surfaces = scale(data["samples"])
        map_index, qpi, bias = data["map_index"], data["qpi"], data["bias_mV"]
    with np.load(train_path, allow_pickle=False) as data:
        train_qpi, train_quantile = data["qpi"].astype(np.float32), data["energy_quantile"].astype(float)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, saved = load_vae(vae_path, device)
    train_fs = fermi_images(train_path)
    theory = encode(model, np.concatenate([train_fs, fermi_images(validation_path)]), device)
    scaler = StandardScaler().fit(theory)
    pca = PCA(n_components=N_COMPONENTS, random_state=SEED).fit(scaler.transform(theory))
    theory_features = pca.transform(scaler.transform(theory))
    features = pca.transform(scaler.transform(encode(model, surfaces, device)))

    rows, models, k = select_clusters(features)
    mixture = models[k]
    labels = mixture.predict(features)
    radius = ring_radius(surfaces)
    order = np.argsort([np.median(radius[labels == c]) for c in range(k)])
    labels = np.argsort(order)[labels]
    probabilities = mixture.predict_proba(features)[:, order]
    theory_probabilities = mixture.predict_proba(theory_features)[:, order][:len(train_fs)]

    def write(name, header, table):
        with (output_dir / name).open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(table)

    write("k_selection.csv", list(rows[0]), [list(r.values()) for r in rows])
    write("samples.csv", ["draw", "map_index", "bias_mV", "cluster", "probability", "pc1", "pc2"],
          [[i, int(m), float(bias[m]), int(c), float(p), float(a), float(b)] for i, (m, c, p, a, b)
           in enumerate(zip(map_index, labels, probabilities.max(axis=1), features[:, 0], features[:, 1]))])
    percentiles = training_distance(train_qpi, qpi)
    write("populations.csv", ["map_index", "bias_mV", "training_distance_percentile"]
          + [f"cluster_{c + 1}" for c in range(k)],
          [[i, float(bias[i]), float(percentiles[i])]
           + list(np.bincount(labels[map_index == i], minlength=k) / np.sum(map_index == i))
           for i in range(len(bias))])
    bins = np.linspace(0, 1, 11)
    write("theory.csv", ["band_quantile"] + [f"cluster_{c + 1}" for c in range(k)],
          [[float((lo + hi) / 2)] + list(theory_probabilities[(train_quantile >= lo) & (train_quantile < hi)].mean(axis=0))
           for lo, hi in zip(bins[:-1], bins[1:])])
    summary = {"clusters": k, "vae_best_epoch": int(saved["best_epoch"]),
               "pca_explained_variance": pca.explained_variance_ratio_.tolist(),
               "draws_per_map": int(np.sum(map_index == 0)),
               "median_training_distance_percentile": float(np.median(percentiles))}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    vae = commands.add_parser("train-vae")
    vae.add_argument("--train", type=Path, required=True)
    vae.add_argument("--validation", type=Path, required=True)
    vae.add_argument("--output", type=Path, required=True)
    run = commands.add_parser("cluster")
    for name in ("posterior", "vae", "train", "validation", "output-dir"):
        run.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train-vae":
        train_vae(args.train, args.validation, args.output)
    else:
        print(json.dumps(cluster(args.posterior, args.vae, args.train, args.validation, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
