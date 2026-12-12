"""Aggregate water structure features and create comparison figures."""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

from .water_structure import STATE_NAMES


def _load_tasks(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows:
        raise ValueError("task manifest is empty")
    seen = set()
    for row in rows:
        if not all((row.get(k) or "").strip() for k in ("group", "feature_path")):
            raise ValueError("task manifest needs nonempty group and feature_path columns")
        feature = Path(row["feature_path"])
        row["feature_path"] = str(feature if feature.is_absolute() else path.parent / feature)
        identity = (row["group"], Path(row["feature_path"]).resolve())
        if identity in seen:
            raise ValueError(f"duplicate feature for group {row['group']}")
        seen.add(identity)
    return rows


def _combine(rows: list[dict[str, str]]) -> dict[str, dict[str, np.ndarray | int]]:
    import numpy as np

    grouped: dict[str, list[dict[str, np.ndarray | int]]] = {}
    definitions = set()
    for row in rows:
        feature_path = Path(row["feature_path"])
        if not feature_path.is_file():
            raise FileNotFoundError(feature_path)
        sidecar = feature_path.with_suffix('.json')
        if sidecar.exists():
            definition = json.loads(sidecar.read_text()).get('hydrogen_bond_definition')
            if definition is not None:
                definitions.add(json.dumps(definition, sort_keys=True))
        if len(definitions) > 1:
            raise ValueError("incompatible hydrogen-bond definitions")
        with np.load(feature_path, allow_pickle=False) as data:
            item: dict[str, np.ndarray | int] = {
                "nearest_oh": data["nearest_oh"].copy(),
                "state": data["state"].copy(),
                "hb_edges": data["hb_edges"].copy(),
                "largest_component": data["largest_component"].copy(),
                "n_oxygen": int(data["n_oxygen"][0]),
            }
        n = len(item['state'])
        if n == 0 or int(item['n_oxygen']) <= 0:
            raise ValueError("empty features or invalid oxygen count")
        for name in ('nearest_oh', 'hb_edges', 'largest_component'):
            if len(item[name]) != n or not np.isfinite(item[name]).all():
                raise ValueError("non-finite or misaligned features")
        if not np.isin(item['state'], np.arange(len(STATE_NAMES))).all():
            raise ValueError("invalid geometric state")
        grouped.setdefault(row["group"], []).append(item)

    combined: dict[str, dict[str, np.ndarray | int]] = {}
    for group, items in grouped.items():
        oxygen_counts = {int(item["n_oxygen"]) for item in items}
        if len(oxygen_counts) != 1:
            raise ValueError(f"mixed oxygen counts in {group}: {oxygen_counts}")
        combined[group] = {
            "nearest_oh": np.concatenate(
                [np.asarray(item["nearest_oh"]) for item in items], axis=0
            ),
            "state": np.concatenate(
                [np.asarray(item["state"]) for item in items]
            ),
            "hb_edges": np.concatenate(
                [np.asarray(item["hb_edges"]) for item in items]
            ),
            "largest_component": np.concatenate(
                [np.asarray(item["largest_component"]) for item in items]
            ),
            "n_oxygen": oxygen_counts.pop(),
            "systems": len(items),
        }
    return combined


def _oh_stats(values: np.ndarray) -> dict[str, float | int]:
    import numpy as np

    values = np.asarray(values, dtype=float).reshape(-1)
    return {
        "count": int(values.size),
        "mean_A": float(np.mean(values)),
        "std_A": float(np.std(values)),
        "q01_A": float(np.quantile(values, 0.01)),
        "q05_A": float(np.quantile(values, 0.05)),
        "q50_A": float(np.quantile(values, 0.50)),
        "q95_A": float(np.quantile(values, 0.95)),
        "q99_A": float(np.quantile(values, 0.99)),
        "fraction_gt_1p10": float(np.mean(values > 1.10)),
        "fraction_gt_1p20": float(np.mean(values > 1.20)),
        "fraction_gt_1p30": float(np.mean(values > 1.30)),
    }


def _summarize(data: dict[str, dict[str, np.ndarray | int]]) -> dict[str, object]:
    import numpy as np

    output: dict[str, object] = {}
    for group, item in data.items():
        state = np.asarray(item["state"])
        nearest_oh = np.asarray(item["nearest_oh"])
        n_oxygen = int(item["n_oxygen"])
        hb_per_water = np.asarray(item["hb_edges"], dtype=float) / n_oxygen
        component_fraction = (
            np.asarray(item["largest_component"], dtype=float) / n_oxygen
        )
        states: dict[str, object] = {}
        for code, name in enumerate(STATE_NAMES):
            selected = state == code
            states[name] = {
                "frames": int(np.count_nonzero(selected)),
                "nearest_oh": _oh_stats(nearest_oh[selected])
                if np.any(selected)
                else None,
                "hydrogen_bond_edges_per_water": {
                    "mean": float(np.mean(hb_per_water[selected])),
                    "std": float(np.std(hb_per_water[selected])),
                }
                if np.any(selected)
                else None,
                "largest_hbond_component_fraction": {
                    "mean": float(np.mean(component_fraction[selected])),
                    "std": float(np.std(component_fraction[selected])),
                }
                if np.any(selected)
                else None,
            }
        output[group] = {
            "label": group,
            "systems": int(item["systems"]),
            "frames": int(len(state)),
            "n_oxygen": n_oxygen,
            "state_counts": {
                name: int(np.count_nonzero(state == code))
                for code, name in enumerate(STATE_NAMES)
            },
            "nearest_oh": _oh_stats(nearest_oh),
            "hydrogen_bond_edges_per_water": {
                "mean": float(np.mean(hb_per_water)),
                "std": float(np.std(hb_per_water)),
                "q05": float(np.quantile(hb_per_water, 0.05)),
                "q50": float(np.quantile(hb_per_water, 0.50)),
                "q95": float(np.quantile(hb_per_water, 0.95)),
            },
            "largest_hbond_component_fraction": {
                "mean": float(np.mean(component_fraction)),
                "q05": float(np.quantile(component_fraction, 0.05)),
                "q50": float(np.quantile(component_fraction, 0.50)),
                "q95": float(np.quantile(component_fraction, 0.95)),
            },
            "states": states,
        }
    return output


def _setup_plotting() -> object:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 160,
            "savefig.dpi": 220,
        }
    )
    return plt


def _density(values: np.ndarray, bins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import numpy as np

    hist, edges = np.histogram(values, bins=bins, density=True)
    return 0.5 * (edges[:-1] + edges[1:]), hist


def _plot_oh(data: dict[str, dict[str, np.ndarray | int]], output: Path) -> None:
    import numpy as np

    plt = _setup_plotting()
    values_all = np.concatenate([np.asarray(item["nearest_oh"]).ravel() for item in data.values()])
    low, high = float(values_all.min()), float(values_all.max())
    padding = max((high-low)*0.02, 0.01)
    bins = np.linspace(low-padding, high+padding, 191)
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    for group in data:
        values = np.asarray(data[group]["nearest_oh"]).reshape(-1)
        x, y = _density(values, bins)
        axes[0].plot(x, y, label=group)
        axes[1].semilogy(
            x, np.maximum(y, 1e-6), label=group
        )
    axes[0].set_ylabel("Probability density (1/Å)")
    axes[1].set_ylabel("Probability density (1/Å, log scale)")
    for axis in axes:
        axis.set_xlabel("Nearest O–H distance (Å)")
        axis.set_xlim(bins[0], bins[-1])
        axis.grid(alpha=0.2)
    axes[0].legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(output / "oh_distribution_all.png", bbox_inches="tight")
    figure.savefig(output / "oh_distribution_all.pdf", bbox_inches="tight")
    plt.close(figure)


def _plot_state_conditioned(
    data: dict[str, dict[str, np.ndarray | int]], output: Path
) -> None:
    import numpy as np

    plt = _setup_plotting()
    values_all = np.concatenate([np.asarray(item["nearest_oh"]).ravel() for item in data.values()])
    low, high = float(values_all.min()), float(values_all.max())
    padding = max((high-low)*0.02, 0.01)
    bins = np.linspace(low-padding, high+padding, 191)
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), sharey=True)
    for axis, (state_code, title) in zip(
        axes, ((0, "Neutral-like frames"), (1, "Single ion-pair frames"))
    ):
        for group in data:
            state = np.asarray(data[group]["state"])
            values = np.asarray(data[group]["nearest_oh"])[state == state_code]
            if values.size == 0:
                continue
            x, y = _density(values.reshape(-1), bins)
            axis.plot(x, y, label=group)
        axis.set_title(title)
        axis.set_xlabel("Nearest O–H distance (Å)")
        axis.set_xlim(bins[0], bins[-1])
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Probability density (1/Å)")
    axes[0].legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(output / "oh_distribution_state_conditioned.png", bbox_inches="tight")
    figure.savefig(output / "oh_distribution_state_conditioned.pdf", bbox_inches="tight")
    plt.close(figure)


def _plot_hbond(data: dict[str, dict[str, np.ndarray | int]], output: Path) -> None:
    import numpy as np

    plt = _setup_plotting()
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    for group in data:
        n_oxygen = int(data[group]["n_oxygen"])
        hb = np.asarray(data[group]["hb_edges"], dtype=float) / n_oxygen
        component = (
            np.asarray(data[group]["largest_component"], dtype=float) / n_oxygen
        )
        x, y = _density(hb, np.linspace(0.0, max(1.0, float(hb.max()) * 1.05), 81))
        axes[0].plot(x, y, label=group)
        x, y = _density(component, np.linspace(0.0, 1.0, 51))
        axes[1].plot(x, y, label=group)
    axes[0].set_xlabel("Hydrogen-bond edges per oxygen")
    axes[0].set_ylabel("Probability density")
    axes[1].set_xlabel("Largest H-bond component / oxygen count")
    axes[1].set_ylabel("Probability density")
    for axis in axes:
        axis.grid(alpha=0.2)
    axes[0].legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(output / "hydrogen_bond_network.png", bbox_inches="tight")
    figure.savefig(output / "hydrogen_bond_network.pdf", bbox_inches="tight")
    plt.close(figure)


def _format_percent(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def _write_report(summary: dict[str, object], output: Path) -> None:
    lines = ["# Water structure comparison", "",
             "Geometric nearest-oxygen ownership is not an electronic charge assignment.",
             "Hydrogen-bond cutoffs are recorded in each extraction sidecar; compare compatible definitions only.", "",
             "| Group | Systems | Frames | O-H mean (A) | O-H q95 (A) | H-bond edges/O |",
             "|---|---:|---:|---:|---:|---:|"]
    for group, item in summary.items():
        lines.append(f"| {group} | {item['systems']} | {item['frames']} | "
                     f"{item['nearest_oh']['mean_A']:.5f} | {item['nearest_oh']['q95_A']:.5f} | "
                     f"{item['hydrogen_bond_edges_per_water']['mean']:.5f} |")
    lines += ["", "Differences may reflect sampling, composition, density, or source selection. "
              "This report establishes neither ensemble equivalence nor convergence.", ""]
    (output / "REPORT.md").write_text("\n".join(lines))


def aggregate(tasks: Path, output: Path, *, plot: bool = False) -> dict[str, object]:
    rows = _load_tasks(tasks)
    data = _combine(rows)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"choose a new comparison directory: {output}")
    summary = _summarize(data)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "report"
        stage.mkdir()
        (stage / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        if plot:
            _plot_oh(data, stage)
            _plot_state_conditioned(data, stage)
            _plot_hbond(data, stage)
        _write_report(summary, stage)
        stage.rename(output)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    summary = aggregate(arguments.tasks, arguments.output, plot=arguments.plot)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
