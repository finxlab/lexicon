"""Build the frozen Stage 1 language artifact.

Usage:
    python pre_main.py
    python pre_main.py --config configs/stage1_lora_appendix.yaml
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import torch
import yaml

from src.language.stage1 import Stage1Config, build_stage1_artifact

REPO = Path(__file__).resolve().parent
DEFAULT_CONFIG = REPO / "configs" / "config.yaml"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing Stage 1 artifact deliberately",
    )
    return parser


def _load_config(path: Path) -> Stage1Config:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return Stage1Config.from_mapping(data.get("stage1", data), root=REPO)


def main(argv: list[str] | None = None) -> Path:
    args = _parser().parse_args(argv)
    config = _load_config(args.config)
    config = replace(
        config,
        requested_device=args.device or config.requested_device,
        out=args.out or config.out,
        overwrite=args.overwrite,
    )
    if config.out.exists() and not config.overwrite:
        saved = config.out
        print(f"Using frozen Stage 1 artifact: {saved}")
    else:
        saved = build_stage1_artifact(config)
    payload = torch.load(saved, map_location="cpu", weights_only=False)
    print(f"Saved {saved} with embeddings shape {tuple(payload['embeddings'].shape)}")
    print(f"Selected basis: {payload['metadata']['selected_basis']}")
    return saved


if __name__ == "__main__":
    main()
