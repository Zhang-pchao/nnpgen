"""Summarize paired LAMMPS timings from an explicit portable JSON manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import tempfile
from pathlib import Path

LOOP = re.compile(r"Loop time of (\S+) on (\d+) procs for (\d+) steps with (\d+) atoms")
LOOP_LINE = re.compile(r"^[ \t]*Loop time of [^\n]*", re.MULTILINE)


def _positive(value, name):
    try:
        if isinstance(value, bool):
            raise ValueError
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a positive number") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def parse_log(path, loop_index, timestep_fs):
    """Use a zero-based explicit loop index; never guess which run was timed."""
    path = Path(path)
    payload = path.read_bytes()
    text = payload.decode("utf-8", errors="replace")
    if re.search(r"^\s*ERROR(?:\s|:)", text, re.MULTILINE):
        raise ValueError(f"LAMMPS error in {path}")
    matches = list(LOOP_LINE.finditer(text))
    if type(loop_index) is not int or loop_index < 0 or loop_index >= len(matches):
        raise ValueError(f"invalid loop_index {loop_index} for {path} ({len(matches)} loops)")
    selected = matches[loop_index]
    match = LOOP.fullmatch(selected.group().strip())
    if not match:
        raise ValueError(f"malformed loop {loop_index} in {path}")
    seconds = _positive(match[1], "loop seconds")
    steps, atoms, procs = int(match[3]), int(match[4]), int(match[2])
    if min(steps, atoms, procs) <= 0:
        raise ValueError("timed loop must have positive steps, atoms and processes")
    timestep_fs = _positive(timestep_fs, "timestep_fs")
    end = matches[loop_index + 1].start() if loop_index + 1 < len(matches) else len(text)
    tail = text[selected.end():end]
    sections = {}
    for line in tail.splitlines():
        fields = [v.strip() for v in line.split("|")]
        # LAMMPS may include an additional %CPU column after the average time.
        if len(fields) in (6, 7) and fields[0] in {"Pair", "Bond", "Kspace", "Neigh", "Comm", "Output", "Modify", "Other"}:
            value = float(fields[2])
            if not math.isfinite(value) or value < 0:
                raise ValueError("invalid timing breakdown")
            sections[fields[0]] = value
    return {"log": str(path.resolve()), "log_sha256": hashlib.sha256(payload).hexdigest(),
            "loop_index": loop_index, "loop_s": seconds, "steps": steps,
            "natoms": atoms, "processes": procs, "timestep_fs": timestep_fs,
            "ms_step": seconds * 1000 / steps,
            "ns_day": steps * timestep_fs * 0.0864 / seconds, "section_s": sections}


def summarize(manifest):
    manifest = Path(manifest).resolve()
    payload = manifest.read_bytes()
    contract = json.loads(payload)
    required = {"baseline", "candidate", "timestep_fs", "runs"}
    if not isinstance(contract, dict) or not required.issubset(contract):
        raise ValueError(f"{manifest} requires baseline, candidate, timestep_fs and runs")
    baseline, candidate = contract["baseline"], contract["candidate"]
    if (any(not isinstance(model, str) or not model.strip() for model in (baseline, candidate))
            or baseline.strip() == candidate.strip()):
        raise ValueError("baseline and candidate must be distinct nonempty names")
    rows = contract["runs"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("runs must be a nonempty list")
    timestep = _positive(contract["timestep_fs"], "timestep_fs")
    pairs, timings, logs = {}, [], set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not {"pair", "model", "log", "loop_index"}.issubset(row):
            raise ValueError(f"runs[{index}] requires pair, model, log and loop_index")
        if type(row["pair"]) not in (str, int) or not str(row["pair"]).strip():
            raise ValueError(f"runs[{index}].pair must be an integer or nonempty string")
        if not isinstance(row["log"], str) or not row["log"].strip():
            raise ValueError(f"runs[{index}].log must be a path")
        if _positive(row.get("timestep_fs", timestep), "timestep_fs") != timestep:
            raise ValueError(f"runs[{index}].timestep_fs differs from the manifest timestep")
        model = row["model"]
        if model not in (baseline, candidate):
            raise ValueError(f"unknown model {model}")
        pair = str(row["pair"])
        selected = pairs.setdefault(pair, {})
        if model in selected:
            raise ValueError(f"duplicate arm in pair {pair}")
        path = Path(row["log"])
        path = (manifest.parent / path).resolve() if not path.is_absolute() else path.resolve()
        stat = path.stat()
        identity = stat.st_dev, stat.st_ino
        if identity in logs:
            raise ValueError("a log cannot represent multiple independent arms")
        logs.add(identity)
        result = parse_log(path, row["loop_index"], timestep)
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
            if a[key] != timings[0][key]:
                raise ValueError(f"cannot pool pair {pair}: {key} differs across pairs. Use separate manifests.")
        ratios.append({"pair": pair, "candidate_over_baseline": b["ns_day"] / a["ns_day"]})
    summary = {}
    for model in (baseline, candidate):
        summary[model] = {}
        for metric in ("ms_step", "ns_day"):
            values = [r[metric] for r in timings if r["model"] == model]
            summary[model][metric] = {"median": statistics.median(values), "min": min(values), "max": max(values)}
    values = [r["candidate_over_baseline"] for r in ratios]
    return {"schema": "nnpgen.paired-benchmark.v1", "baseline": baseline, "candidate": candidate,
            "manifest_sha256": hashlib.sha256(payload).hexdigest(),
            "timings": timings, "summary": summary, "paired_ratios": ratios,
            "ratio_of_medians": summary[candidate]["ns_day"]["median"] / summary[baseline]["ns_day"]["median"],
            "paired_ratio_median": statistics.median(values), "paired_ratio_range": [min(values), max(values)],
            "declared_protocol": contract.get("protocol", {}),
            "qualification": "The timestep is supplied by the manifest. Hardware, initial state, model identity, backend parity, trajectory stability and scientific acceptance require separate evidence."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New report directory.")
    args = parser.parse_args(argv)
    report = summarize(args.manifest)
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(f"choose a new benchmark report directory: {args.output}")
    contents = json.dumps(report, indent=2, allow_nan=False) + "\n"
    lines = ["# Paired LAMMPS benchmark", "", "| Pair | Model | ms/step | ns/day |", "|---|---|---:|---:|"]
    for row in report["timings"]:
        lines.append(f"| {row['pair']} | {row['model']} | {row['ms_step']:.6f} | {row['ns_day']:.6f} |")
    lines += ["", f"Candidate/baseline ratio of medians: {report['ratio_of_medians']:.6f}.",
              f"Median paired ratio: {report['paired_ratio_median']:.6f}; range: {report['paired_ratio_range']}.",
              "", report["qualification"], "Repeated short trials are not a confidence interval.", ""]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "report"
        stage.mkdir()
        (stage / "report.json").write_text(contents, encoding="utf-8")
        (stage / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
        stage.rename(args.output)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
