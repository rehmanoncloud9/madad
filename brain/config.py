"""User defaults from `.madad.json` (project root) — CLI flags still win.

Shape (all keys optional):
    {"k": 10, "mode": "hybrid", "ann": "lsh", "engine": "...",
     "data_dir": "data", "model": "sentence-transformers/..."}

Kept deliberately tiny: this file exists so the GUI/CLI agree on defaults,
not as a second config system.
"""

from __future__ import annotations

import json
import os

CONFIG_FILENAME = ".madad.json"
ALLOWED_KEYS = ("k", "mode", "ann", "engine", "data_dir", "model",
                "profiles")


class ConfigError(Exception):
    pass


def load_config(path: str | None = None) -> dict:
    """Read the dotfile; a missing file is an empty config, a corrupt one is
    a loud error (fail loud — never silently ignore user intent).

    Optional `profiles` block holds named presets merged over defaults when
    a command runs with --profile <name>:
        {"k": 5, "profiles": {"exam": {"k": 10, "mode": "hybrid"}}}
    """
    path = path or os.path.join(os.getcwd(), CONFIG_FILENAME)
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        try:
            doc = json.load(f)
        except ValueError as e:
            raise ConfigError(f"{path}: not valid JSON: {e}") from e
    if not isinstance(doc, dict):
        raise ConfigError(f"{path}: expected a JSON object")
    unknown = set(doc) - set(ALLOWED_KEYS)
    if unknown:
        raise ConfigError(
            f"{path}: unknown key(s) {sorted(unknown)} — allowed: "
            f"{', '.join(ALLOWED_KEYS)}")
    profiles = doc.get("profiles")
    if profiles is not None and not isinstance(profiles, dict):
        raise ConfigError(f"{path}: 'profiles' must be an object of presets")
    return doc


def profile_defaults(config: dict, profile_name: str | None) -> dict:
    """The preset for `profile_name` (empty dict when absent/None)."""
    if not profile_name:
        return {}
    profiles = config.get("profiles") or {}
    preset = profiles.get(profile_name)
    if preset is None:
        known = ", ".join(sorted(profiles)) or "none"
        raise ConfigError(
            f"unknown profile '{profile_name}' (defined: {known})")
    if not isinstance(preset, dict):
        raise ConfigError(f"profile '{profile_name}' must be an object")
    unknown = set(preset) - set(ALLOWED_KEYS) - {"profiles"}
    if unknown:
        raise ConfigError(f"profile '{profile_name}': unknown key(s) "
                          f"{sorted(unknown)}")
    return preset


def apply_config(args: object, config: dict, keys: tuple = ALLOWED_KEYS) -> None:
    """Fill `None`-defaulted argparse attributes from the config in place.
    Explicit CLI flags always win because argparse only leaves them None
    when the flag was absent."""
    for key in keys:
        if getattr(args, key, None) is None and key in config:
            setattr(args, key, config[key])
