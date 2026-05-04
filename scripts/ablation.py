from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import subprocess
import statistics
import sys
from typing import Dict, List


def _ci95(values: List[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean = statistics.mean(values)
    if len(values) == 1:
        return mean, 0.0
    std = statistics.stdev(values)
    return mean, 1.96 * std / math.sqrt(len(values))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run policy ablations for MAPPO dynamic routing.")
    parser.add_argument("--episodes", type=int, default=40, help="Training episodes per ablation variant.")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device for train/eval.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    variants: List[Dict] = [
        {"name": "remove_r_loop", "reward_overrides": ["loop=0.0"], "disable_queue_feature": False},
        {"name": "remove_r_progress", "reward_overrides": ["progress=0.0"], "disable_queue_feature": False},
        {"name": "remove_queue_feature", "reward_overrides": [], "disable_queue_feature": True},
    ]

    eval_rows: List[Dict[str, str]] = []
    ckpt_dir = project_root / "artifacts" / "checkpoints"
    log_dir = project_root / "artifacts" / "logs"
    eval_dir = project_root / "artifacts" / "eval"
    report_dir = project_root / "reports"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    for variant in variants:
        name = variant["name"]
        print(f"[ablation] training variant={name}")
        train_cmd = [
            sys.executable,
            str(project_root / "scripts" / "train.py"),
            "--episodes",
            str(args.episodes),
            "--device",
            args.device,
            "--report-path",
            f"reports/train_full_run_{name}.md",
        ]
        if variant["disable_queue_feature"]:
            train_cmd.append("--disable-queue-feature")
        if variant["reward_overrides"]:
            train_cmd.extend(["--reward-override", *variant["reward_overrides"]])

        rc = subprocess.call(train_cmd)
        if rc != 0:
            return rc

        base_ckpt = ckpt_dir / f"mappo_ep{args.episodes}.pt"
        if not base_ckpt.exists():
            print(f"[ablation] missing checkpoint: {base_ckpt}")
            return 2
        variant_ckpt = ckpt_dir / f"{name}_ep{args.episodes}.pt"
        variant_ckpt.write_bytes(base_ckpt.read_bytes())

        base_metrics = log_dir / "train_metrics.csv"
        if base_metrics.exists():
            variant_metrics = log_dir / f"train_metrics_{name}.csv"
            variant_metrics.write_bytes(base_metrics.read_bytes())

        print(f"[ablation] evaluating variant={name}")
        eval_csv_name = f"eval_{name}.csv"
        eval_cmd = [
            sys.executable,
            str(project_root / "scripts" / "eval.py"),
            "--policy-only",
            "--include-policy",
            "--checkpoint",
            str(variant_ckpt),
            "--policy-name",
            name,
            "--device",
            args.device,
            "--csv-name",
            eval_csv_name,
            "--report-path",
            f"reports/eval_{name}.md",
        ]
        if variant["disable_queue_feature"]:
            eval_cmd.append("--disable-queue-feature")
        if variant["reward_overrides"]:
            eval_cmd.extend(["--reward-override", *variant["reward_overrides"]])
        rc = subprocess.call(eval_cmd)
        if rc != 0:
            return rc

        csv_path = eval_dir / eval_csv_name
        if csv_path.exists():
            with csv_path.open("r", encoding="utf-8") as fp:
                reader = csv.DictReader(fp)
                for row in reader:
                    eval_rows.append(row)

    summary_csv = eval_dir / "ablation_eval.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as fp:
        fieldnames = ["method", "seed", "pdr", "mean_delay_ms", "p95_delay_ms", "throughput_mbps", "drop_ratio", "illegal_rate"]
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for row in eval_rows:
            writer.writerow(row)

    grouped: Dict[str, List[Dict[str, str]]] = {}
    for row in eval_rows:
        grouped.setdefault(row["method"], []).append(row)

    report_lines = [
        "# Ablation Summary",
        "",
        f"- Variants: `{', '.join(v['name'] for v in variants)}`",
        f"- Episodes per variant: `{args.episodes}`",
        f"- Device: `{args.device}`",
        f"- Summary CSV: `{summary_csv}`",
        "- Per-variant reports: `reports/eval_remove_r_loop.md`, `reports/eval_remove_r_progress.md`, `reports/eval_remove_queue_feature.md`",
        "",
        "## CI95 Summary",
        "",
        "| Variant | PDR | MeanDelay(ms) | P95Delay(ms) | Throughput(Mbps) | DropRatio | IllegalRate |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in [v["name"] for v in variants]:
        rows = grouped.get(name, [])
        pdr = _ci95([float(x["pdr"]) for x in rows])
        mean_delay = _ci95([float(x["mean_delay_ms"]) for x in rows])
        p95 = _ci95([float(x["p95_delay_ms"]) for x in rows])
        throughput = _ci95([float(x["throughput_mbps"]) for x in rows])
        drop = _ci95([float(x["drop_ratio"]) for x in rows])
        illegal = _ci95([float(x["illegal_rate"]) for x in rows])
        report_lines.append(
            f"| {name} | {pdr[0]:.4f} ± {pdr[1]:.4f} | {mean_delay[0]:.2f} ± {mean_delay[1]:.2f} | "
            f"{p95[0]:.2f} ± {p95[1]:.2f} | {throughput[0]:.4f} ± {throughput[1]:.4f} | "
            f"{drop[0]:.4f} ± {drop[1]:.4f} | {illegal[0]:.4f} ± {illegal[1]:.4f} |"
        )
    report_lines.extend(
        [
            "",
            "## Notes",
            "",
            "- These are short-run ablations intended to validate the experimental pipeline.",
            "- For thesis-grade conclusions, increase episodes and re-run with long-horizon checkpoints.",
            "",
        ]
    )
    report = "\n".join(report_lines)
    (report_dir / "ablation_summary.md").write_text(report, encoding="utf-8")
    print("[ablation] completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

