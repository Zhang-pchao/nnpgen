"""Configuration defaults and TOML/env loading for nnpgen.

The package defaults are intentionally portable. Site-specific paths should be
provided through a TOML config file, environment variables, or explicit CLI
arguments.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

from ._config_file import ENV_KEYS, SCHEMA_VERSION, apply_config_environment, read_config_file


PACKAGE_ROOT = Path(__file__).resolve().parent
TEMPLATE_ROOT = PACKAGE_ROOT / "templates"


def _path_from_env(name: str, default: Union[Path, str]) -> Path:
    return Path(os.environ.get(name, str(default))).expanduser()


def _str_from_env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class NnpgenConfig:
    project_root: Path
    run_root: Path
    plan_root: Path
    poscar_pool_root: Path
    model_path: Path
    conda_env: str
    md_template: Path
    post_template: Path
    vasp_root: Path
    vasp_smoke_root: Path
    vasp_run_root: Path
    vasp_incar_template: Path
    vasp_pbs_template: Path
    vasp_potcar_org_dir: Path
    vasp_potcar_cat_dir: Path
    default_remote_host: str

    def as_env(self) -> Dict[str, str]:
        return {
            "NNPGEN_PROJECT_ROOT": str(self.project_root),
            "NNPGEN_RUN_ROOT": str(self.run_root),
            "NNPGEN_PLAN_ROOT": str(self.plan_root),
            "NNPGEN_POSCAR_POOL_ROOT": str(self.poscar_pool_root),
            "NNPGEN_MODEL_PATH": str(self.model_path),
            "NNPGEN_CONDA_ENV": self.conda_env,
            "NNPGEN_MD_TEMPLATE": str(self.md_template),
            "NNPGEN_POST_TEMPLATE": str(self.post_template),
            "NNPGEN_VASP_ROOT": str(self.vasp_root),
            "NNPGEN_VASP_SMOKE_ROOT": str(self.vasp_smoke_root),
            "NNPGEN_VASP_RUN_ROOT": str(self.vasp_run_root),
            "NNPGEN_VASP_INCAR_TEMPLATE": str(self.vasp_incar_template),
            "NNPGEN_VASP_PBS_TEMPLATE": str(self.vasp_pbs_template),
            "NNPGEN_VASP_POTCAR_ORG_DIR": str(self.vasp_potcar_org_dir),
            "NNPGEN_VASP_POTCAR_CAT_DIR": str(self.vasp_potcar_cat_dir),
            "NNPGEN_DEFAULT_REMOTE_HOST": self.default_remote_host,
        }


DEFAULT_CONFIG = NnpgenConfig(
    project_root=Path.cwd(),
    run_root=Path.cwd() / "runs",
    plan_root=Path.cwd() / "plans",
    poscar_pool_root=Path.cwd() / "poscar_pool",
    model_path=Path.cwd() / "models" / "mace.model",
    conda_env="",
    md_template=TEMPLATE_ROOT / "run_md_single_frame.sbatch",
    post_template=TEMPLATE_ROOT / "run_post_single_frame.sbatch",
    vasp_root=Path.cwd() / "remote_vasp",
    vasp_smoke_root=Path.cwd() / "remote_vasp" / "smoke",
    vasp_run_root=Path.cwd() / "remote_vasp" / "run",
    vasp_incar_template=Path.cwd() / "remote_vasp" / "template" / "incar" / "INCAR",
    vasp_pbs_template=Path.cwd() / "remote_vasp" / "template" / "script" / "vasp.pbs",
    vasp_potcar_org_dir=Path.cwd() / "remote_vasp" / "template" / "potcar" / "org",
    vasp_potcar_cat_dir=Path.cwd() / "remote_vasp" / "template" / "potcar" / "cat",
    default_remote_host="",
)


def load_config(
    config_path: Optional[Union[Path, str]] = None,
    cli_overrides: Optional[Mapping[str, Any]] = None,
    env: Mapping[str, str] | None = None,
) -> NnpgenConfig:
    """Load config with precedence: CLI > environment > TOML file > defaults."""

    source_env: Dict[str, str] = dict(os.environ if env is None else env)
    if config_path:
        flat = read_config_file(config_path)
        for key, env_name in ENV_KEYS.items():
            if env_name not in source_env and key in flat and flat[key] is not None:
                source_env[env_name] = str(flat[key])

    overrides = dict(cli_overrides or {})

    def pick_path(attr: str, env_name: str, default: Path) -> Path:
        if attr in overrides and overrides[attr] is not None:
            return Path(str(overrides[attr])).expanduser()
        return Path(source_env.get(env_name, str(default))).expanduser()

    def pick_str(attr: str, env_name: str, default: str) -> str:
        if attr in overrides and overrides[attr] is not None:
            return str(overrides[attr])
        return source_env.get(env_name, default)

    project = pick_path("project_root", "NNPGEN_PROJECT_ROOT", Path.cwd())
    vasp = pick_path("vasp_root", "NNPGEN_VASP_ROOT", project / "remote_vasp")
    template = vasp / "template"

    return NnpgenConfig(
        project_root=project,
        run_root=pick_path("run_root", "NNPGEN_RUN_ROOT", project / "runs"),
        plan_root=pick_path("plan_root", "NNPGEN_PLAN_ROOT", project / "plans"),
        poscar_pool_root=pick_path("poscar_pool_root", "NNPGEN_POSCAR_POOL_ROOT", project / "poscar_pool"),
        model_path=pick_path("model_path", "NNPGEN_MODEL_PATH", project / "models" / "mace.model"),
        conda_env=pick_str("conda_env", "NNPGEN_CONDA_ENV", DEFAULT_CONFIG.conda_env),
        md_template=pick_path("md_template", "NNPGEN_MD_TEMPLATE", DEFAULT_CONFIG.md_template),
        post_template=pick_path("post_template", "NNPGEN_POST_TEMPLATE", DEFAULT_CONFIG.post_template),
        vasp_root=vasp,
        vasp_smoke_root=pick_path("vasp_smoke_root", "NNPGEN_VASP_SMOKE_ROOT", vasp / "smoke"),
        vasp_run_root=pick_path("vasp_run_root", "NNPGEN_VASP_RUN_ROOT", vasp / "run"),
        vasp_incar_template=pick_path("vasp_incar_template", "NNPGEN_VASP_INCAR_TEMPLATE", template / "incar" / "INCAR"),
        vasp_pbs_template=pick_path("vasp_pbs_template", "NNPGEN_VASP_PBS_TEMPLATE", template / "script" / "vasp.pbs"),
        vasp_potcar_org_dir=pick_path("vasp_potcar_org_dir", "NNPGEN_VASP_POTCAR_ORG_DIR", template / "potcar" / "org"),
        vasp_potcar_cat_dir=pick_path("vasp_potcar_cat_dir", "NNPGEN_VASP_POTCAR_CAT_DIR", template / "potcar" / "cat"),
        default_remote_host=pick_str("default_remote_host", "NNPGEN_DEFAULT_REMOTE_HOST", DEFAULT_CONFIG.default_remote_host),
    )


_CONFIG = load_config()

PROJECT_ROOT = _CONFIG.project_root
RUN_ROOT = _CONFIG.run_root
DEFAULT_POSCAR_POOL_ROOT = _CONFIG.poscar_pool_root
DEFAULT_PLAN_ROOT = _CONFIG.plan_root

DEFAULT_MODEL_PATH = _CONFIG.model_path
DEFAULT_CONDA_ENV = _CONFIG.conda_env
DEFAULT_TEMPLATE = _CONFIG.md_template
DEFAULT_POST_TEMPLATE = _CONFIG.post_template

DEFAULT_STEPS = int(_str_from_env("NNPGEN_DEFAULT_STEPS", "100"))
DEFAULT_TEMPERATURE_K = float(_str_from_env("NNPGEN_DEFAULT_TEMPERATURE_K", "300.0"))
DEFAULT_TIMESTEP_FS = float(_str_from_env("NNPGEN_DEFAULT_TIMESTEP_FS", "1.0"))
DEFAULT_FRICTION_PER_FS = float(_str_from_env("NNPGEN_DEFAULT_FRICTION_PER_FS", "0.004"))
DEFAULT_INTERVAL = int(_str_from_env("NNPGEN_DEFAULT_INTERVAL", "20"))
DEFAULT_DEVICE = _str_from_env("NNPGEN_DEFAULT_DEVICE", "gpu")

DEFAULT_FRAME_STRIDE = int(_str_from_env("NNPGEN_DEFAULT_FRAME_STRIDE", "1"))
DEFAULT_FRAME_START = int(_str_from_env("NNPGEN_DEFAULT_FRAME_START", "0"))
DEFAULT_FRAME_MAX = None

DEFAULT_PARTITION = _str_from_env("NNPGEN_DEFAULT_PARTITION", "")
DEFAULT_QOS = _str_from_env("NNPGEN_DEFAULT_QOS", "")
DEFAULT_GPUS_PER_NODE = _str_from_env("NNPGEN_DEFAULT_GPUS_PER_NODE", "1")
DEFAULT_NODES = int(_str_from_env("NNPGEN_DEFAULT_NODES", "1"))
DEFAULT_NTASKS = int(_str_from_env("NNPGEN_DEFAULT_NTASKS", "1"))
DEFAULT_CPUS_PER_TASK = int(_str_from_env("NNPGEN_DEFAULT_CPUS_PER_TASK", "1"))
DEFAULT_WALLTIME = _str_from_env("NNPGEN_DEFAULT_WALLTIME", "")
DEFAULT_OMP_NUM_THREADS = int(_str_from_env("NNPGEN_DEFAULT_OMP_NUM_THREADS", "1"))

DEFAULT_POST_NODES = int(_str_from_env("NNPGEN_DEFAULT_POST_NODES", "1"))
DEFAULT_POST_NTASKS = int(_str_from_env("NNPGEN_DEFAULT_POST_NTASKS", "1"))
DEFAULT_POST_CPUS_PER_TASK = int(_str_from_env("NNPGEN_DEFAULT_POST_CPUS_PER_TASK", "1"))
DEFAULT_POST_WALLTIME = _str_from_env("NNPGEN_DEFAULT_POST_WALLTIME", "")
DEFAULT_POST_OMP_NUM_THREADS = int(_str_from_env("NNPGEN_DEFAULT_POST_OMP_NUM_THREADS", "1"))

# Optional preference for POSCAR and DP output. Other elements sort alphabetically.
ELEMENT_ORDER = list(dict.fromkeys(
    symbol.strip() for symbol in _str_from_env("NNPGEN_ELEMENT_ORDER", "").split(",") if symbol.strip()
))
if any(not re.fullmatch(r"[A-Z][a-z]?", symbol) for symbol in ELEMENT_ORDER):
    raise ValueError("NNPGEN_ELEMENT_ORDER must contain comma-separated element symbols")

VASP15_ROOT = _CONFIG.vasp_root
VASP15_SMOKE_ROOT = _CONFIG.vasp_smoke_root
VASP15_RUN_ROOT = _CONFIG.vasp_run_root
VASP15_INCAR_TEMPLATE = _CONFIG.vasp_incar_template
VASP15_PBS_TEMPLATE = _CONFIG.vasp_pbs_template
VASP15_POTCAR_ORG_DIR = _CONFIG.vasp_potcar_org_dir
VASP15_POTCAR_CAT_DIR = _CONFIG.vasp_potcar_cat_dir
DEFAULT_REMOTE_HOST = _CONFIG.default_remote_host

VASP_PLAN_STATUSES = [
    "planned",
    "transferred",
    "prepared",
    "submitted",
    "running",
    "finished",
    "failed",
]
