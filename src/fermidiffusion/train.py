"""Train the conditional diffusion model on one dataset.

    python -m fermidiffusion.train --config configs/dcond64.json \
        --train train.npz --validation validation.npz --output-dir weights/

Writes ``noise_model.pth`` and ``encoder.pth`` for the epoch with the lowest
validation loss, and ``training_history.json`` with both loss curves. The
validation loss uses the same noise and timesteps every epoch, so it can be
compared across epochs.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import Augment, PairDataset
from .model import build, load_config


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def validation_loss(ddpm, noise_model, encoder, loader, seed: int, device) -> float:
    noise_model.eval()
    encoder.eval()
    values = []
    devices = [torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices), torch.no_grad():
        torch.manual_seed(seed)
        for target, qpi in loader:
            target, qpi = target.to(device), qpi.to(device)
            t = torch.randint(0, ddpm.num_timesteps, (target.shape[0],), device=device)
            values.append(float(ddpm.loss(noise_model, target, t, encoder(qpi))))
    return float(np.mean(values))


def train(config: dict, train_path, validation_path, output_dir, device=None) -> dict:
    settings = config["training"]
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(settings["seed"])

    augment = Augment(**settings["augmentation"])
    workers = settings["num_workers"]
    train_loader = DataLoader(PairDataset(train_path, augment), settings["batch_size"],
                              shuffle=True, num_workers=workers)
    validation_loader = DataLoader(PairDataset(validation_path), settings["batch_size"],
                                   shuffle=False, num_workers=workers)

    ddpm, noise_model, encoder = build(config)
    for module in (ddpm, noise_model, encoder):
        module.to(device)
    optimizer = torch.optim.Adam(list(noise_model.parameters()) + list(encoder.parameters()),
                                 lr=settings["learning_rate"])

    history = {"training_loss": [], "validation_loss": [], "best_epoch": None,
               "best_validation_loss": None}
    for epoch in range(1, settings["epochs"] + 1):
        noise_model.train()
        encoder.train()
        total = 0.0
        for target, qpi in train_loader:
            target, qpi = target.to(device), qpi.to(device)
            # Classifier-free guidance: train on the null (zero) context for a fraction of samples.
            dropped = torch.rand(target.shape[0], device=device) < settings["condition_dropout"]
            context = encoder(qpi)
            context = torch.where(dropped[:, None, None, None], torch.zeros_like(context), context)
            optimizer.zero_grad()
            t = torch.randint(0, ddpm.num_timesteps, (target.shape[0],)).to(device)
            loss = ddpm.loss(noise_model, target, t, context)
            loss.backward()
            total += loss.item()
            optimizer.step()
        history["training_loss"].append(total / len(train_loader))
        current = validation_loss(ddpm, noise_model, encoder, validation_loader,
                                  settings["validation_seed"], device)
        history["validation_loss"].append(current)
        print(f"Epoch {epoch}/{settings['epochs']} - Loss: {history['training_loss'][-1]:.4f}"
              f" - Validation: {current:.4f}", flush=True)
        if history["best_validation_loss"] is None or current < history["best_validation_loss"]:
            history["best_epoch"], history["best_validation_loss"] = epoch, current
            torch.save(noise_model.state_dict(), output_dir / "noise_model.pth")
            torch.save(encoder.state_dict(), output_dir / "encoder.pth")
        (output_dir / "training_history.json").write_text(json.dumps(history, indent=2) + "\n")
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    train(load_config(args.config), args.train, args.validation, args.output_dir)


if __name__ == "__main__":
    main()
