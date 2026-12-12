#!/usr/bin/env python
"""Reference-protocol benchmark driver for Meta Muse-Glimmer-30B LoRA FSDP2 on 8 GPUs.

Reuses Halo's unmodified reference benchmark building blocks (``data.py``, ``launching.py``, ``recording.py``,
``judging.py``, ``provenance.py``) with a standalone row specification under ``scripts/benchmarks/meta/`` so nothing
under ``scripts/benchmarks/reference/`` is modified.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmarks.reference.compare import (  # noqa: E402
    LAUNCH_TIMEOUT_S,
    _inputs_changed,
    _measure,
    _open_root,
    _resolve_max_batch,
    _same_in_every_launch,
    launch_plan,
    resolve_base_commit,
)
from scripts.benchmarks.reference.data import build_row  # noqa: E402
from scripts.benchmarks.reference.judging import (  # noqa: E402
    MIN_REPEATS,
    build_measurement,
    judge_point,
    judge_row,
    report_text,
)
from scripts.benchmarks.reference.launching import (  # noqa: E402
    Job,
    launch_overrides,
    require_cpus,
    require_gpus,
    resolve_model_dir,
    resolve_warm_up,
)
from scripts.benchmarks.reference.provenance import (  # noqa: E402
    create_base_tree,
    head_state,
    require_data,
    tree_file_digests,
)
from scripts.benchmarks.reference.rows import (  # noqa: E402
    resolve_points,
    resolve_row_points,
    row_point_label,
    select_points,
)

MUSE_CONFIG_REL = "scripts/benchmarks/meta/muse_glimmer_30b_sft_lora_fsdp2.yaml"

MUSE_ROW = {
    "id": "muse-glimmer-30b-sft-lora-fsdp2",
    "category": "step-time",
    "method": "sft",
    "script": "scripts/training/sft.py",
    "recipe": "examples/sft/muse_glimmer/muse-glimmer-30b-fsdp2-lora.yaml",
    "config": MUSE_CONFIG_REL,
    "launcher": "torchrun",
    "nproc": 8,
    "dp": 8,
    "unit": "tokens",
    "env": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
    "model": {
        "id": "meta-models/Muse-Glimmer-30B",
        "revision": "1297fd7dfeac4598948a5d15886968435c81c2b7",
    },
    "dataset": {
        "id": "HuggingFaceH4/ultrachat_200k",
        "config": None,
        "split": "train_sft",
        "revision": "8049631c405ae6576f93f445c6b8166f76f5505a",
    },
    "points": [
        {"seq": 1024, "batch": 1},
        {"seq": 1024, "batch": "max"},
        {"seq": 2048, "batch": 1},
        {"seq": 2048, "batch": "max"},
        {"seq": 4096, "batch": 1},
        {"seq": 4096, "batch": "max"},
        {"seq": 8192, "batch": 1},
        {"seq": 8192, "batch": "max"},
        {"seq": 16384, "batch": 1},
        {"seq": 16384, "batch": "max"},
        {"seq": 32768, "batch": 1},
        {"seq": 32768, "batch": "max"},
    ],
    "max_batch_tokens": 65536,
    "steps": 25,
    "max_batch_probe": 6,
    "checks": ["batch_digests", "step1_loss", "loss_band", "loss_mean"],
    "status": "ready",
    "notes": "Meta Muse-Glimmer-30B LoRA SFT (FSDP2 across 8 GPUs) on canonical UltraChat rows.",
}


def build_muse_data(root: Path, lengths: list[int]) -> dict[str, str]:
    """Build canonical SFT rows for ``MUSE_ROW`` at every requested sequence length."""
    build_row(MUSE_ROW, root, lengths)
    return require_data(root, MUSE_ROW, lengths)


def ensure_muse_data(root: Path, lengths: list[int]) -> dict[str, str]:
    try:
        return require_data(root, MUSE_ROW, lengths)
    except FileNotFoundError:
        return build_muse_data(root, lengths)


def cmd_data(args) -> int:
    root = _open_root(args.root)
    lengths = args.seq or sorted({p["seq"] for p in MUSE_ROW["points"]})
    digests = build_muse_data(root, lengths)
    print(json.dumps(digests, indent=2))
    return 0


def cmd_measure(args) -> int:
    require_gpus(MUSE_ROW)
    root = _open_root(args.root)
    row = dict(MUSE_ROW)
    if args.steps:
        row["steps"] = args.steps
    selected = select_points(row, args.points) if args.points else resolve_row_points(row)
    lengths = sorted({p.seq for p in selected})
    data_sha256 = ensure_muse_data(root, lengths)
    out = Path(args.out).absolute() if args.out else root / "measure" / row["id"]
    head = head_state(REPO_ROOT, exclude=(root, out))
    template = (REPO_ROOT / row["config"]).read_text(encoding="utf-8")
    job = Job(
        row=row,
        template=template,
        overrides=tuple(launch_overrides(row, yaml.safe_load(template))),
        trees={"head": REPO_ROOT},
        root=root,
        out=out,
        timeout=args.timeout,
        identity=json.dumps({"head": head}, sort_keys=True),
        repo=REPO_ROOT,
        head=head,
        model_dir=resolve_model_dir(row),
        warm_up="point",
    )
    for point in selected:
        run_dir = out / point.key / "head-1"
        recording = _measure(replace(job, warm_up=""), point, "head", 0)
        measurement = build_measurement(row, point, recording, data_sha256[str(point.seq)])
        (run_dir / "measure.json").write_text(json.dumps(measurement, indent=2), encoding="utf-8")
        print(f"[muse-measure] {point.label}: {json.dumps(measurement)}", flush=True)
    return 0


def cmd_run(args) -> int:
    started = time.monotonic()
    if args.repeats < MIN_REPEATS:
        raise SystemExit(f"--repeats must be >= {MIN_REPEATS}, got {args.repeats}")
    require_gpus(MUSE_ROW)
    base_commit = resolve_base_commit(args.base, os.environ)
    cpus = require_cpus(MUSE_ROW)
    root = _open_root(args.root)
    out = Path(args.out).absolute() if args.out else root / "results" / MUSE_ROW["id"]
    row_points = resolve_row_points(MUSE_ROW)
    selected = select_points(MUSE_ROW, args.points) if args.points else row_points
    lengths = sorted({p.seq for p in selected})
    data_sha256 = ensure_muse_data(root, lengths)
    base_tree = create_base_tree(REPO_ROOT, base_commit, root / "trees" / base_commit)
    exported = tree_file_digests(base_tree)
    head = head_state(REPO_ROOT, exclude=(root, out))
    template = (REPO_ROOT / MUSE_ROW["config"]).read_text(encoding="utf-8")
    job = Job(
        row=MUSE_ROW,
        template=template,
        overrides=tuple(launch_overrides(MUSE_ROW, yaml.safe_load(template))),
        trees={"base": base_tree, "head": REPO_ROOT},
        root=root,
        out=out,
        timeout=args.timeout,
        identity=json.dumps({"base": base_commit, "head": head, "cpus": cpus}, sort_keys=True),
        repo=REPO_ROOT,
        head=head,
        model_dir=resolve_model_dir(MUSE_ROW),
        warm_up=resolve_warm_up(MUSE_ROW),
    )
    max_batch: list[dict] = []
    resolved = resolve_points(selected, functools.partial(_resolve_max_batch, job, history=max_batch))
    points = list(dict.fromkeys(resolved.values()))
    launches: dict[tuple[str, str], list[dict | None]] = {}
    for point, side, repeat in launch_plan(points, args.repeats):
        launches.setdefault((point.key, side), []).append(_measure(job, point, side, repeat))
    judged = [
        judge_point(p, launches[p.key, "base"], launches[p.key, "head"], MUSE_ROW["checks"], MUSE_ROW["unit"])
        for p in points
    ]
    verdict = judge_row(judged)
    changed = head_state(REPO_ROOT, exclude=(root, out)) != head
    inputs_changed = _inputs_changed(root, MUSE_ROW, lengths, data_sha256, base_tree, exported)
    if changed or inputs_changed:
        verdict = verdict | {"failed": [*verdict["failed"], *inputs_changed], "pass": False}
    recordings = [rec for runs in launches.values() for rec in runs if rec is not None]
    row_keys, selected_keys = [p.key for p in row_points], [p.key for p in selected]
    result = {
        "row": MUSE_ROW["id"],
        "method": MUSE_ROW["method"],
        "launcher": MUSE_ROW["launcher"],
        "unit": MUSE_ROW["unit"],
        "model": MUSE_ROW["model"],
        "cpus_pinned": cpus,
        "warm_up": job.warm_up,
        "base_commit": base_commit,
        "head_commit": head["commit"],
        "head": head,
        "head_changed_during_run": changed,
        "config": MUSE_ROW["config"],
        "kit": {},
        "kit_modified": False,
        "gpu_name": _same_in_every_launch(recordings, "gpu_name"),
        "world_size": _same_in_every_launch(recordings, "world_size"),
        "versions": _same_in_every_launch(recordings, "versions"),
        "data_sha256": data_sha256,
        "repeats": args.repeats,
        "steps": MUSE_ROW["steps"],
        "seed": 42,
        "points_complete": set(row_keys) == set(selected_keys),
        "points_missing": [k for k in row_keys if k not in selected_keys],
        "points_outside_row": [k for k in selected_keys if k not in row_keys],
        "row_points": [
            {"key": k, "measured": resolved[k].key, "label": row_point_label(p, resolved[k])}
            for k, p in zip(selected_keys, selected, strict=True)
        ],
        "max_batch": max_batch,
        "points": judged,
        "verdict": verdict,
        "wall_seconds": round(time.monotonic() - started, 1),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(report_text(result))
    return 0 if verdict["pass"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Meta Muse-Glimmer-30B LoRA FSDP2 (base vs head).")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_data = sub.add_parser("data")
    p_data.add_argument("--root", default=None)
    p_data.add_argument("--seq", type=int, action="append")
    p_data.set_defaults(func=cmd_data)

    p_meas = sub.add_parser("measure")
    p_meas.add_argument("--root", default=None)
    p_meas.add_argument("--out", default=None)
    p_meas.add_argument("--points", default="")
    p_meas.add_argument("--steps", type=int, default=None)
    p_meas.add_argument("--timeout", type=float, default=LAUNCH_TIMEOUT_S)
    p_meas.set_defaults(func=cmd_measure)

    p_run = sub.add_parser("run")
    p_run.add_argument("--base", default=None)
    p_run.add_argument("--root", default=None)
    p_run.add_argument("--out", default=None)
    p_run.add_argument("--points", default="")
    p_run.add_argument("--repeats", type=int, default=MIN_REPEATS)
    p_run.add_argument("--timeout", type=float, default=LAUNCH_TIMEOUT_S)
    p_run.set_defaults(func=cmd_run)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
