from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Dict


def _parse_reward_overrides(values: list[str]) -> Dict[str, float]:
    overrides: Dict[str, float] = {}
    for item in values:
        if "=" not in item:
            raise ValueError(f"Invalid reward override '{item}', expected key=value.")
        key, raw = item.split("=", 1)
        key = key.strip()
        if key not in {"goal", "delay", "loss", "loop", "progress"}:
            raise ValueError(f"Unsupported reward key '{key}'.")
        overrides[key] = float(raw)
    return overrides


def main() -> int:
    parser = argparse.ArgumentParser(description="Train MAPPO (CTDE) for dynamic routing.")
    parser.add_argument("--episodes", type=int, default=None, help="Override episode count.")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device, e.g. cpu or cuda.")
    parser.add_argument(
        "--reward-override",
        type=str,
        nargs="*",
        default=[],
        help="Reward ablation overrides, e.g. loop=0.0 progress=0.0",
    )
    parser.add_argument(
        "--disable-queue-feature",
        action="store_true",
        help="Disable queue-length feature in observations (for ablation).",
    )
    parser.add_argument(
        "--report-path",
        type=str,
        default="reports/train_full_run.md",
        help="Output markdown report path relative to project root.",
    )
    parser.add_argument(
        "--metrics-csv-name",
        type=str,
        default="train_metrics.csv",
        help="Output metrics CSV filename under artifacts/logs.",
    )
    parser.add_argument(
        "--append-metrics",
        action="store_true",
        help="Append to existing metrics CSV instead of overwriting.",
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Checkpoint path for resume training.",
    )
    parser.add_argument(
        "--start-episode",
        type=int,
        default=1,
        help="Episode index to start from (use 301 when resuming from ep300).",
    )
    parser.add_argument(
        "--rollout-steps-override",
        type=int,
        default=None,
        help="Override rollout steps for runtime budgeted long-run validation.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.train.mappo_trainer import MAPPOTrainer
    import yaml

    reward_overrides = _parse_reward_overrides(args.reward_override)
    run_start = time.perf_counter()

    trainer = MAPPOTrainer(
        project_root=project_root,
        device=args.device,
        reward_weight_overrides=reward_overrides,
        include_queue_feature=not args.disable_queue_feature,
        rollout_steps_override=args.rollout_steps_override,
    )
    resume_episode = 0
    if args.resume_from:
        ckpt_path = Path(args.resume_from)
        if not ckpt_path.is_absolute():
            ckpt_path = project_root / ckpt_path
        resume_episode = trainer.load_checkpoint(ckpt_path)

    stats = trainer.train(
        override_episodes=args.episodes,
        start_episode=args.start_episode,
        metrics_csv_name=args.metrics_csv_name,
        append_metrics=args.append_metrics,
    )
    elapsed_s = time.perf_counter() - run_start

    last = stats[-1] if stats else None
    planned_episodes = args.episodes
    if planned_episodes is None:
        with (project_root / "config" / "train.yaml").open("r", encoding="utf-8") as fp:
            cfg = yaml.safe_load(fp)
        planned_episodes = int(cfg["training"]["episodes"])

    print("Training finished.")
    if last is not None:
        print(
            f"episode={last.episode} pdr={last.pdr:.4f} "
            f"drop_ratio={last.drop_ratio:.4f} actor_loss={last.actor_loss:.4f} "
            f"critic_loss={last.critic_loss:.4f}"
        )
    metrics_csv = project_root / "artifacts" / "logs" / args.metrics_csv_name
    checkpoints_dir = project_root / "artifacts" / "checkpoints"
    last_ckpt = checkpoints_dir / f"mappo_ep{planned_episodes}.pt"
    print(f"metrics_csv={metrics_csv}")
    print(f"checkpoints_dir={checkpoints_dir}")

    report_path = project_root / args.report_path
    report_path.parent.mkdir(parents=True, exist_ok=True)
    best_pdr = max((s.pdr for s in stats), default=0.0)
    avg_last10_pdr = (
        sum(s.pdr for s in stats[-10:]) / max(len(stats[-10:]), 1)
        if stats
        else 0.0
    )
    last_pdr = last.pdr if last is not None else 0.0
    last_drop = last.drop_ratio if last is not None else 0.0
    report = (
        "# Training Full Run\n\n"
        f"- Device: `{args.device}`\n"
        f"- Episodes: `{planned_episodes}`\n"
        f"- Start episode: `{args.start_episode}`\n"
        f"- Resume from checkpoint: `{args.resume_from if args.resume_from else 'none'}`\n"
        f"- Resume checkpoint episode: `{resume_episode}`\n"
        f"- Append metrics: `{args.append_metrics}`\n"
        f"- Rollout steps override: `{args.rollout_steps_override if args.rollout_steps_override else 'none'}`\n"
        f"- Elapsed(s): `{elapsed_s:.2f}`\n"
        f"- Queue feature enabled: `{not args.disable_queue_feature}`\n"
        f"- Reward overrides: `{reward_overrides if reward_overrides else 'none'}`\n"
        f"- Last episode PDR: `{last_pdr:.4f}`\n"
        f"- Last episode drop ratio: `{last_drop:.4f}`\n"
        f"- Best PDR: `{best_pdr:.4f}`\n"
        f"- Avg PDR (last10): `{avg_last10_pdr:.4f}`\n"
        f"- Metrics CSV: `{metrics_csv}`\n"
        f"- Last checkpoint: `{last_ckpt}`\n"
    )
    report_path.write_text(report, encoding="utf-8")
    print(f"report={report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

