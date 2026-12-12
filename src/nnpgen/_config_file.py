"""Read project settings before modules bind their default paths."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Mapping, MutableMapping, Optional, Union

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.9 and 3.10
    import tomli as tomllib


SCHEMA_VERSION = "nnpgen.config.v1"


ENV_KEYS = {
    "paths.project_root": "NNPGEN_PROJECT_ROOT",
    "paths.run_root": "NNPGEN_RUN_ROOT",
    "paths.plan_root": "NNPGEN_PLAN_ROOT",
    "paths.poscar_pool_root": "NNPGEN_POSCAR_POOL_ROOT",
    "md.model_path": "NNPGEN_MODEL_PATH",
    "md.conda_env": "NNPGEN_CONDA_ENV",
    "md.template": "NNPGEN_MD_TEMPLATE",
    "md.post_template": "NNPGEN_POST_TEMPLATE",
    "dft.vasp_root": "NNPGEN_VASP_ROOT",
    "dft.vasp_smoke_root": "NNPGEN_VASP_SMOKE_ROOT",
    "dft.vasp_run_root": "NNPGEN_VASP_RUN_ROOT",
    "dft.incar_template": "NNPGEN_VASP_INCAR_TEMPLATE",
    "dft.pbs_template": "NNPGEN_VASP_PBS_TEMPLATE",
    "dft.potcar_org_dir": "NNPGEN_VASP_POTCAR_ORG_DIR",
    "dft.potcar_cat_dir": "NNPGEN_VASP_POTCAR_CAT_DIR",
    "remote.default_host": "NNPGEN_DEFAULT_REMOTE_HOST",
}


def _flatten_config(data: Mapping[str, Any]) -> Dict[str, Any]:
    flat: Dict[str, Any] = {}
    for section, values in data.items():
        if not isinstance(values, Mapping):
            continue
        for key, value in values.items():
            flat[f"{section}.{key}"] = value
    return flat


def read_config_file(path: Union[Path, str]) -> Dict[str, Any]:
    config_path = Path(path).expanduser()
    with config_path.open("rb") as handle:
        data = tomllib.load(handle)
    for key, value in data.items():
        if key != "schema_version" and (not isinstance(value, dict)
                                        or not any(field.startswith(key + ".") for field in ENV_KEYS)):
            raise ValueError(f"Unknown config section or invalid value in {config_path}: {key}")
    if data.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION:
        raise ValueError(f"Unsupported config schema in {config_path}, expected {SCHEMA_VERSION}")
    flat = _flatten_config(data)
    unknown = sorted(set(flat) - ENV_KEYS.keys())
    if unknown:
        raise ValueError(f"Unknown config keys in {config_path}: {', '.join(unknown)}")
    for key, value in flat.items():
        if not isinstance(value, str) or (not value.strip() and key not in {"md.conda_env", "remote.default_host"}):
            raise ValueError(f"Invalid config value for {key} in {config_path}, expected a string")
    return flat


def apply_config_environment(
    config_path: Optional[Union[Path, str]] = None,
    env: MutableMapping[str, str] | None = None,
) -> Dict[str, str]:
    """Apply TOML config values to env without overriding existing variables."""

    target_env = env if env is not None else os.environ
    applied: Dict[str, str] = {}
    if not config_path:
        return applied

    flat = read_config_file(config_path)
    for key, env_name in ENV_KEYS.items():
        if env_name in target_env:
            continue
        if key in flat and flat[key] is not None:
            value = str(flat[key])
            target_env[env_name] = value
            applied[env_name] = value
    return applied
