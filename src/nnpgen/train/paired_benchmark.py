"""Summarize paired LAMMPS timings from an explicit portable JSON manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
from pathlib import Path

LOOP = re.compile(r"Loop time of ([\d.eE+-]+) on (\d+) procs for (\d+) steps with (\d+) atoms")


def _positive(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def parse_log(path, loop_index, timestep_fs):
    """Use a zero-based explicit loop index; never guess which run was timed."""
    path = Path(path)
    text = path.read_text()
    if re.search(r"^\s*ERROR(?:\s|:)", text, re.MULTILINE):
        raise ValueError(f"LAMMPS error in {path}")
    matches = list(LOOP.finditer(text))
    if not isinstance(loop_index, int) or loop_index < 0 or loop_index >= len(matches):
        raise ValueError(f"invalid loop_index {loop_index} for {path} ({len(matches)} loops)")
    match = matches[loop_index]
    seconds = _positive(match[1], "loop seconds")
    steps, atoms, procs = int(match[3]), int(match[4]), int(match[2])
    if min(steps, atoms, procs) <= 0:
        raise ValueError("timed loop must have positive steps, atoms and processes")
    timestep_fs = _positive(timestep_fs, "timestep_fs")
    tail = text[match.end():matches[loop_index + 1].start() if loop_index + 1 < len(matches) else len(text)]
    sections = {}
    for line in tail.splitlines():
        fields = [v.strip() for v in line.split("|")]
        if len(fields) == 6 and fields[0] in {"Pair", "Bond", "Kspace", "Neigh", "Comm", "Output", "Modify", "Other"}:
            value = float(fields[2])
            if not math.isfinite(value) or value < 0:
                raise ValueError("invalid timing breakdown")
            sections[fields[0]] = value
    return {"log": str(path.resolve()), "log_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "loop_index": loop_index, "loop_s": seconds, "steps": steps,
            "natoms": atoms, "processes": procs, "timestep_fs": timestep_fs,
            "ms_step": seconds * 1000 / steps,
            "ns_day": steps * timestep_fs * 0.0864 / seconds, "section_s": sections}


def summarize(manifest):
    manifest = Path(manifest).resolve()
    contract = json.loads(manifest.read_text())
    baseline, candidate = contract["baseline"], contract["candidate"]
    if not isinstance(baseline, str) or not isinstance(candidate, str) or not baseline or not candidate or baseline == candidate:
        raise ValueError("baseline and candidate must be distinct nonempty names")
    rows = contract["runs"]
    if not rows:
        raise ValueError("runs must not be empty")
    pairs, timings, logs = {}, [], set()
    for row in rows:
        model = row["model"]
        if model not in (baseline, candidate):
            raise ValueError(f"unknown model {model}")
        pair = str(row["pair"])
        selected = pairs.setdefault(pair, {})
        if model in selected:
            raise ValueError(f"duplicate arm in pair {pair}")
        path = Path(row["log"])
        path = (manifest.parent / path).resolve() if not path.is_absolute() else path.resolve()
        if path in logs:
            raise ValueError("a log cannot represent multiple independent arms")
        logs.add(path)
        result = parse_log(path, row["loop_index"], contract["timestep_fs"])
        result.update(pair=pair, model=model)
        selected[model] = result
        timings.append(result)
    ratios = []
    for pair, arms in pairs.items():
        if set(arms) != {baseline, candidate}:
            raise ValueError(f"incomplete pair {pair}")
        a, b = arms[baseline], arms[candidate]
        for key in ("steps", "natoms", "processes"):
            if a[key] != b[key]:
                raise ValueError(f"pair {pair} has mismatched {key}")
        ratios.append({"pair": pair, "candidate_over_baseline": b["ns_day"] / a["ns_day"]})
    summary = {}
    for model in (baseline, candidate):
        summary[model] = {}
        for metric in ("ms_step", "ns_day"):
            values = [r[metric] for r in timings if r["model"] == model]
            summary[model][metric] = {"median": statistics.median(values), "min": min(values), "max": max(values)}
    values = [r["candidate_over_baseline"] for r in ratios]
    return {"schema": "nnpgen.paired-benchmark.v1", "baseline": baseline, "candidate": candidate,
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "timings": timings, "summary": summary, "paired_ratios": ratios,
            "ratio_of_medians": summary[candidate]["ns_day"]["median"] / summary[baseline]["ns_day"]["median"],
            "paired_ratio_median": statistics.median(values), "paired_ratio_range": [min(values), max(values)],
            "declared_protocol": contract.get("protocol", {}),
            "qualification": "Timing only. Hardware, initial state, model identity, backend parity, trajectory stability and scientific acceptance require separate evidence."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New report directory.")
    args = parser.parse_args(argv)
    report = summarize(args.manifest)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    lines = ["# Paired LAMMPS benchmark", "", "| Pair | Model | ms/step | ns/day |", "|---|---|---:|---:|"]
    for row in report["timings"]:
        lines.append(f"| {row['pair']} | {row['model']} | {row['ms_step']:.6f} | {row['ns_day']:.6f} |")
    lines += ["", f"Candidate/baseline ratio of medians: {report['ratio_of_medians']:.6f}.",
              f"Median paired ratio: {report['paired_ratio_median']:.6f}; range: {report['paired_ratio_range']}.",
              "", report["qualification"], "Repeated short trials are not a confidence interval.", ""]
    (args.output / "REPORT.md").write_text("\n".join(lines))
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
