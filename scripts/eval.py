from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import csv
import math
import statistics
import sys
from typing import Callable, Dict, List, Optional

import torch
import yaml


@dataclass
class EvalRow:
    method: str
    seed: int
    pdr: float
    mean_delay_ms: float
    p95_delay_ms: float
    throughput_mbps: float
    drop_ratio: float
    illegal_rate: float


def _ci95(values: List[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean = statistics.mean(values)
    if len(values) == 1:
        return mean, 0.0
    std = statistics.stdev(values)
    half = 1.96 * std / math.sqrt(len(values))
    return mean, half


def _run_one(env, baseline_fn: Callable, max_steps: int = 600):
    obs = env.reset()
    done = False
    step = 0
    illegal = 0.0
    forwarded = 0.0
    info = {}
    while not done and step < max_steps:
        snapshot = env.current_snapshot()
        actions = baseline_fn(obs, snapshot, env.num_nodes)
        obs, _rewards, done, info = env.step(actions)
        step += 1
        illegal += info["illegal_action_count"]
        forwarded += info["forwarded_packets"]

    generated = float(info.get("generated_packets_total", 0.0))
    delivered = float(info.get("delivered_packets_total", 0.0))
    dropped = float(info.get("dropped_packets_total", 0.0))
    return {
        "pdr": delivered / max(generated, 1.0),
        "mean_delay_ms": float(info.get("mean_delay_ms", 0.0)),
        "p95_delay_ms": float(info.get("p95_delay_ms", 0.0)),
        "throughput_mbps": float(info.get("throughput_mbps", 0.0)),
        "drop_ratio": dropped / max(generated, 1.0),
        "illegal_rate": illegal / max(forwarded, 1.0),
    }


def _plot_metric_bars(plot_dir: Path, summary: Dict[str, Dict[str, tuple[float, float]]]) -> None:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return

    metrics = ["pdr", "mean_delay_ms", "p95_delay_ms", "throughput_mbps"]
    for metric in metrics:
        labels = list(summary.keys())
        means = [summary[name][metric][0] for name in labels]
        cis = [summary[name][metric][1] for name in labels]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(labels, means, yerr=cis, capsize=4)
        ax.set_title(f"{metric} (mean ± CI95)")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(plot_dir / f"eval_{metric}_ci95.png", dpi=150)
        plt.close(fig)


def _resolve_checkpoint(project_root: Path, explicit_path: Optional[str]) -> Path:
    if explicit_path:
        ckpt = Path(explicit_path)
        if not ckpt.is_absolute():
            ckpt = project_root / ckpt
        return ckpt
    ckpt_dir = project_root / "artifacts" / "checkpoints"
    candidates = sorted(ckpt_dir.glob("mappo_ep*.pt"))
    if not candidates:
        raise FileNotFoundError("No MAPPO checkpoint found under artifacts/checkpoints.")
    return candidates[-1]


def _build_policy_fn(project_root: Path, checkpoint_path: Path, device: str):
    from src.train.mappo_trainer import ActorNet
    from src.env.routing_env import RoutingEnv

    probe_env = RoutingEnv.from_project_root(project_root, seed=11)
    first = next(iter(probe_env.reset().values()))
    obs_dim = len(first["self"] + first["destination"] + first["neighbors"])
    action_dim = len(first["action_mask"])

    actor = ActorNet(obs_dim, action_dim).to(torch.device(device))
    ckpt = torch.load(checkpoint_path, map_location=device)
    actor.load_state_dict(ckpt["actor_state_dict"])
    actor.eval()

    @torch.no_grad()
    def choose_actions_mappo(
        obs: Dict[int, Dict[str, List[float]]],
        _snapshot,
        _num_nodes: int,
    ) -> Dict[int, int]:
        actions: Dict[int, int] = {}
        for node_id, node_obs in obs.items():
            obs_vec = node_obs["self"] + node_obs["destination"] + node_obs["neighbors"]
            obs_tensor = torch.tensor(obs_vec, dtype=torch.float32, device=device)
            mask_tensor = torch.tensor(node_obs["action_mask"], dtype=torch.float32, device=device)
            logits = actor(obs_tensor.unsqueeze(0)).squeeze(0)
            valid = mask_tensor > 0
            if int(valid.sum().item()) <= 0:
                continue
            masked_logits = logits.masked_fill(~valid, -1e9)
            action = int(torch.argmax(masked_logits).item())
            actions[node_id] = action
        return actions

    return choose_actions_mappo


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate baselines and MAPPO policy.")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device for policy inference.")
    parser.add_argument("--max-steps", type=int, default=600, help="Max env steps per rollout.")
    parser.add_argument("--include-policy", action="store_true", help="Include MAPPO policy in evaluation.")
    parser.add_argument("--policy-only", action="store_true", help="Evaluate only MAPPO policy.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint path for MAPPO policy.")
    parser.add_argument("--policy-name", type=str, default="mappo_policy", help="Method name for MAPPO row.")
    parser.add_argument(
        "--disable-queue-feature",
        action="store_true",
        help="Disable queue-length feature in environment observation.",
    )
    parser.add_argument(
        "--reward-override",
        type=str,
        nargs="*",
        default=[],
        help="Reward overrides for env construction, e.g. loop=0.0 progress=0.0",
    )
    parser.add_argument(
        "--csv-name",
        type=str,
        default="eval_metrics.csv",
        help="Output csv filename under artifacts/eval.",
    )
    parser.add_argument(
        "--report-path",
        type=str,
        default="reports/eval_summary.md",
        help="Output report path relative to project root.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.env.routing_env import RoutingEnv
    from src.baselines.shortest_path import choose_actions_shortest_path
    from src.baselines.min_hop import choose_actions_min_hop
    from src.baselines.load_aware import choose_actions_load_aware

    reward_overrides: Dict[str, float] = {}
    for item in args.reward_override:
        if "=" not in item:
            raise ValueError(f"Invalid reward override '{item}', expected key=value.")
        key, raw = item.split("=", 1)
        reward_overrides[key.strip()] = float(raw)

    with (project_root / "config" / "train.yaml").open("r", encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp)
    seeds = [int(s) for s in cfg["training"]["random_seeds"]]

    method_map: Dict[str, Callable] = {
        "shortest_path": choose_actions_shortest_path,
        "min_hop": choose_actions_min_hop,
        "load_aware": lambda obs, _snapshot, _n: choose_actions_load_aware(obs),
    }
    if args.policy_only:
        method_map = {}

    if args.include_policy or args.policy_only:
        checkpoint_path = _resolve_checkpoint(project_root, args.checkpoint)
        method_map[args.policy_name] = _build_policy_fn(project_root, checkpoint_path, args.device)

    rows: List[EvalRow] = []
    for method_name, fn in method_map.items():
        for seed in seeds:
            env = RoutingEnv.from_project_root(
                project_root,
                seed=seed,
                reward_weight_overrides=reward_overrides,
                include_queue_feature=not args.disable_queue_feature,
            )
            result = _run_one(env, fn, max_steps=args.max_steps)
            rows.append(
                EvalRow(
                    method=method_name,
                    seed=seed,
                    pdr=result["pdr"],
                    mean_delay_ms=result["mean_delay_ms"],
                    p95_delay_ms=result["p95_delay_ms"],
                    throughput_mbps=result["throughput_mbps"],
                    drop_ratio=result["drop_ratio"],
                    illegal_rate=result["illegal_rate"],
                )
            )

    out_dir = project_root / "artifacts" / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / args.csv_name
    with csv_path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "method",
                "seed",
                "pdr",
                "mean_delay_ms",
                "p95_delay_ms",
                "throughput_mbps",
                "drop_ratio",
                "illegal_rate",
            ]
        )
        for r in rows:
            writer.writerow(
                [
                    r.method,
                    r.seed,
                    r.pdr,
                    r.mean_delay_ms,
                    r.p95_delay_ms,
                    r.throughput_mbps,
                    r.drop_ratio,
                    r.illegal_rate,
                ]
            )

    grouped: Dict[str, List[EvalRow]] = {}
    for row in rows:
        grouped.setdefault(row.method, []).append(row)

    summary: Dict[str, Dict[str, tuple[float, float]]] = {}
    for method, items in grouped.items():
        summary[method] = {
            "pdr": _ci95([x.pdr for x in items]),
            "mean_delay_ms": _ci95([x.mean_delay_ms for x in items]),
            "p95_delay_ms": _ci95([x.p95_delay_ms for x in items]),
            "throughput_mbps": _ci95([x.throughput_mbps for x in items]),
            "drop_ratio": _ci95([x.drop_ratio for x in items]),
            "illegal_rate": _ci95([x.illegal_rate for x in items]),
        }

    plot_dir = project_root / "artifacts" / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    _plot_metric_bars(plot_dir, summary)

    report_lines = [
        "# Evaluation Summary",
        "",
        "Metrics are reported as mean ± CI95 across seeds.",
        "",
        f"- Methods: `{', '.join(summary.keys())}`",
        f"- Queue feature enabled: `{not args.disable_queue_feature}`",
        f"- Reward overrides: `{reward_overrides if reward_overrides else 'none'}`",
        "",
        "| Method | PDR | MeanDelay(ms) | P95Delay(ms) | Throughput(Mbps) | DropRatio | IllegalRate |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in summary.keys():
        s = summary[method]
        report_lines.append(
            "| "
            + method
            + f" | {s['pdr'][0]:.4f} ± {s['pdr'][1]:.4f}"
            + f" | {s['mean_delay_ms'][0]:.2f} ± {s['mean_delay_ms'][1]:.2f}"
            + f" | {s['p95_delay_ms'][0]:.2f} ± {s['p95_delay_ms'][1]:.2f}"
            + f" | {s['throughput_mbps'][0]:.4f} ± {s['throughput_mbps'][1]:.4f}"
            + f" | {s['drop_ratio'][0]:.4f} ± {s['drop_ratio'][1]:.4f}"
            + f" | {s['illegal_rate'][0]:.4f} ± {s['illegal_rate'][1]:.4f} |"
        )

    report = "\n".join(report_lines) + "\n"
    report_path = project_root / args.report_path
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")

    print("Evaluation completed.")
    print(f"csv: {csv_path}")
    print(f"report: {report_path}")
    print(f"plots_dir: {plot_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

