from __future__ import annotations

from pathlib import Path
import csv
import sys
from typing import Dict, List


def _read_train_metrics(csv_path: Path) -> List[Dict[str, float]]:
    if not csv_path.exists():
        return []
    rows: List[Dict[str, float]] = []
    with csv_path.open("r", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            rows.append({k: float(v) if k != "episode" else int(v) for k, v in row.items()})
    return rows


def _read_eval_metrics(csv_path: Path) -> List[Dict[str, float]]:
    if not csv_path.exists():
        return []
    rows: List[Dict[str, float]] = []
    with csv_path.open("r", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            rows.append(
                {
                    "method": row.get("method", row.get("baseline", "unknown")),
                    "seed": int(row["seed"]),
                    "pdr": float(row["pdr"]),
                    "mean_delay_ms": float(row["mean_delay_ms"]),
                    "p95_delay_ms": float(row["p95_delay_ms"]),
                    "throughput_mbps": float(row["throughput_mbps"]),
                    "drop_ratio": float(row["drop_ratio"]),
                    "illegal_rate": float(row["illegal_rate"]),
                }
            )
    return rows


def _safe_plot_train(plot_dir: Path, rows: List[Dict[str, float]]) -> None:
    if not rows:
        return
    try:
        import matplotlib  # type: ignore
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except Exception as exc:
        raise RuntimeError(f"Failed to import matplotlib for train plots: {exc}") from exc

    episodes = [int(r["episode"]) for r in rows]
    pdr = [r["pdr"] for r in rows]
    drop = [r["drop_ratio"] for r in rows]
    actor = [r["actor_loss"] for r in rows]
    critic = [r["critic_loss"] for r in rows]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(episodes, pdr, label="PDR")
    ax.plot(episodes, drop, label="DropRatio")
    if episodes and max(episodes) >= 300:
        ax.axvline(300, linestyle="--", alpha=0.5, label="StageBoundary(ep300)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Metric")
    ax.set_title("Training Quality Curves")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "train_quality_curves.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(episodes, actor, label="ActorLoss")
    ax.plot(episodes, critic, label="CriticLoss")
    if episodes and max(episodes) >= 300:
        ax.axvline(300, linestyle="--", alpha=0.5, label="StageBoundary(ep300)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss Curves")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "train_loss_curves.png", dpi=150)
    plt.close(fig)


def _safe_plot_eval(plot_dir: Path, rows: List[Dict[str, float]]) -> None:
    if not rows:
        return
    try:
        import matplotlib  # type: ignore
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except Exception as exc:
        raise RuntimeError(f"Failed to import matplotlib for eval plots: {exc}") from exc

    by_method: Dict[str, Dict[str, List[float]]] = {}
    for r in rows:
        method = r["method"]
        by_method.setdefault(
            method,
            {"pdr": [], "p95_delay_ms": [], "mean_delay_ms": [], "throughput_mbps": []},
        )
        by_method[method]["pdr"].append(r["pdr"])
        by_method[method]["p95_delay_ms"].append(r["p95_delay_ms"])
        by_method[method]["mean_delay_ms"].append(r["mean_delay_ms"])
        by_method[method]["throughput_mbps"].append(r["throughput_mbps"])

    methods = list(by_method.keys())
    metrics = ["pdr", "p95_delay_ms", "mean_delay_ms", "throughput_mbps"]
    for metric in metrics:
        means = [sum(by_method[m][metric]) / max(len(by_method[m][metric]), 1) for m in methods]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(methods, means)
        ax.set_title(f"Method {metric} comparison")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(plot_dir / f"method_{metric}.png", dpi=150)
        plt.close(fig)


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    plot_dir = project_root / "artifacts" / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    staged_r256_csv = project_root / "artifacts" / "logs" / "train_metrics_1000ep_r256.csv"
    staged_csv = project_root / "artifacts" / "logs" / "train_metrics_1000ep.csv"
    default_csv = project_root / "artifacts" / "logs" / "train_metrics.csv"
    if staged_r256_csv.exists():
        train_csv_path = staged_r256_csv
    elif staged_csv.exists():
        train_csv_path = staged_csv
    else:
        train_csv_path = default_csv
    train_rows = _read_train_metrics(train_csv_path)
    eval_rows = _read_eval_metrics(project_root / "artifacts" / "eval" / "eval_metrics.csv")
    _safe_plot_train(plot_dir, train_rows)
    _safe_plot_eval(plot_dir, eval_rows)

    ablation_csv = project_root / "artifacts" / "eval" / "ablation_eval.csv"
    ablation_rows = _read_eval_metrics(ablation_csv)
    _safe_plot_eval(plot_dir, ablation_rows)

    report_path = project_root / "reports" / "plot_generation.md"
    report = (
        "# Plot Generation\n\n"
        f"- Train rows loaded: {len(train_rows)}\n"
        f"- Train metrics source: `{train_csv_path}`\n"
        f"- Eval rows loaded: {len(eval_rows)}\n"
        f"- Ablation rows loaded: {len(ablation_rows)}\n"
        f"- Output dir: `{plot_dir}`\n"
        "- Generated charts include training curves, method comparison bars, and ablation bars (if matplotlib is available).\n"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    print("Plot generation completed.")
    print(f"report: {report_path}")
    print(f"plots: {plot_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

