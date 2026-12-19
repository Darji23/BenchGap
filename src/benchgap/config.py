"""Load experiment.yaml and fingerprint the settings that affect results."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

SECTIONS = ("trace", "prefix", "model", "server", "slo", "search", "report")

# Where the server lives or how long we wait does not change what is measured.
_NOT_FINGERPRINTED = {
    "trace": {"path", "url"},
    "server": {"host", "port", "base_url", "startup_timeout_s"},
    "search": {"start_rate", "start_users", "coarse_requests", "max_rate", "max_users",
               "min_rate", "repeats", "bracket_step", "tolerance"},
}


class ConfigError(ValueError):
    pass


def load_config(path: str | Path) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text())
    missing = [s for s in (*SECTIONS, "experiment", "seed") if s not in cfg]
    if missing:
        raise ConfigError(f"{path}: missing {', '.join(missing)}")
    if cfg["server"]["mode"] not in ("managed", "external"):
        raise ConfigError("server.mode must be 'managed' or 'external'")
    if cfg["server"]["mode"] == "external" and not cfg["server"].get("base_url"):
        raise ConfigError("server.mode 'external' needs server.base_url")
    p = cfg["prefix"]
    if p["prefix_tokens"] % p["block_tokens"]:
        raise ConfigError("prefix.prefix_tokens must be a multiple of prefix.block_tokens")
    if cfg["server"]["block_size"] % p["block_tokens"]:
        raise ConfigError("server.block_size must be a multiple of prefix.block_tokens")
    if cfg["server"].get("max_model_len", 10**9) < cfg["trace"]["max_total_tokens"]:
        raise ConfigError("server.max_model_len is smaller than trace.max_total_tokens")
    if not 0 < cfg["search"]["tolerance"] < cfg["search"]["bracket_step"] - 1:
        raise ConfigError("search.tolerance must be positive and below bracket_step - 1")
    return cfg


def fingerprint(cfg: dict[str, Any]) -> str:
    """Hash of every setting that can change a single run's result."""
    keep = copy.deepcopy({k: cfg[k] for k in ("trace", "prefix", "model", "server", "slo",
                                              "search", "seed")})
    for section, names in _NOT_FINGERPRINTED.items():
        for name in names:
            keep[section].pop(name, None)
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:16]
