"""YAML config loading with dotted command-line overrides."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def load_config(path: str | Path = "configs/default.yaml", overrides: list[str] | None = None) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        node = cfg
        *parents, last = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[last] = yaml.safe_load(val)
    return cfg


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VAL",
                   help="override config fields (repeatable)")
    return p


def parse_config(parser: argparse.ArgumentParser) -> tuple[argparse.Namespace, dict]:
    args = parser.parse_args()
    return args, load_config(args.config, args.set)


def work_path(cfg: dict, *parts: str) -> Path:
    """File path under work_dir (parent directory is created)."""
    p = Path(cfg["paths"]["work_dir"]).joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def work_dir(cfg: dict, *parts: str) -> Path:
    """Directory under work_dir (created)."""
    p = Path(cfg["paths"]["work_dir"]).joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p
