#!/usr/bin/env python3
"""Link the published checkpoints into a run directory.

    python scripts/link_weights.py results/square_mirrored --source DIR [--verify]

Reads <run>/weights.json and creates <run>/dcond64/weights/{noise_model,encoder}.pth
as symbolic links to the checkpoints it lists. With --source, the files are looked
up by their recorded names anywhere under DIR (e.g. the downloaded weights
archive); without it, at the recorded paths of the published runs. --verify also
checks their SHA256, which takes about a minute.
"""

import argparse
import json
from pathlib import Path

from fermidiffusion.utils import sha256


def locate(entry: dict, source: Path | None) -> Path:
    recorded = Path(entry["path"])
    if source is None:
        return recorded
    matches = sorted(source.rglob(recorded.name))
    if len(matches) != 1:
        raise SystemExit(f"expected one {recorded.name} under {source}, found {len(matches)}")
    return matches[0].resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--source", type=Path, help="folder holding the checkpoint files under their recorded names")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    record = json.loads((args.run_dir / "weights.json").read_text())
    for model, files in record.items():
        if not model.startswith("dcond"):
            continue
        target = args.run_dir / model / "weights"
        target.mkdir(parents=True, exist_ok=True)
        for name, entry in files.items():
            source = locate(entry, args.source)
            if args.verify and sha256(source) != entry["sha256"]:
                raise SystemExit(f"{source} does not match its recorded SHA256")
            link = target / f"{name}.pth"
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(source)
            print(f"{link} -> {source}")


if __name__ == "__main__":
    main()
