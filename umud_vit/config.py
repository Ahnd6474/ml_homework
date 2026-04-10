from __future__ import annotations

import argparse
from typing import Any

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", default="configs/umud_deit_small.yaml")
    return parser.parse_known_args()[0]


def load_config() -> dict[str, Any]:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config["config_path"] = args.config
    return config
