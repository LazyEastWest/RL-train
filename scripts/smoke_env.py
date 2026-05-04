from __future__ import annotations

from pathlib import Path
import random
import statistics
import sys
from typing import Dict


def _random_policy(obs: Dict[int, Dict[str, list]], rng: random.Random) -> Dict[int, int]:
    actions: Dict[int, int] = {}
    for node_id, node_obs in obs.items():
        mask = [int(v) for v in node_obs["action_mask"]]
        valid = [idx for idx, m in enumerate(mask) if m == 1]
        if valid:
            actions[node_id] = rng.choice(valid)
    return actions


def _greedy_policy(obs: Dict[int, Dict[str, list]]) -> Dict[int, int]:
    # Greedy proxy: choose candidate with minimum normalized delay.
    actions: Dict[int, int] = {}
    for node_id, node_obs in obs.items():
        mask = [int(v) for v in node_obs["action_mask"]]
        neighbors = node_obs["neighbors"]
        best_idx = None
        best_delay = float("inf")
        for idx, m in enumerate(mask):
            if m != 1:
                continue
            base = idx * 4
            delay_norm = neighbors[base + 1]
            if delay_norm < best_delay:
                best_delay = delay_norm
                best_idx = idx
        if best_idx is not None:
            actions[node_id] = best_idx
    return actions


def _run_episode(env, policy_name: str, rng: random.Random, max_steps: int = 120):
    obs = env.reset()
    done = False
    step = 0
    illegal = 0.0
    delivered = 0.0
    dropped = 0.0
    forwarded = 0.0
    queue_total = []

    while not done and step < max_steps:
        if policy_name == "random":
            actions = _random_policy(obs, rng)
        elif policy_name == "greedy":
            actions = _greedy_policy(obs)
        else:
            raise ValueError(policy_name)

        obs, _rewards, done, info = env.step(actions)
        step += 1
        illegal += info["illegal_action_count"]
        delivered = info["delivered_packets_total"]
        dropped = info["dropped_packets_total"]
        forwarded += info["forwarded_packets"]
        queue_total.append(info["queue_occupancy_total"])

    generated = info["generated_packets_total"] if step > 0 else 0.0
    pdr = delivered / max(generated, 1.0)
    drop_ratio = dropped / max(generated, 1.0)
    illegal_rate = illegal / max(forwarded, 1.0)
    avg_queue = statistics.mean(queue_total) if queue_total else 0.0
    return {
        "steps": step,
        "generated": generated,
        "delivered": delivered,
        "dropped": dropped,
        "pdr": pdr,
        "drop_ratio": drop_ratio,
        "illegal_rate": illegal_rate,
        "avg_queue_total": avg_queue,
    }


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.env.routing_env import RoutingEnv

    rng = random.Random(7)
    random_env = RoutingEnv.from_project_root(project_root, seed=11)
    greedy_env = RoutingEnv.from_project_root(project_root, seed=11)

    random_result = _run_episode(random_env, policy_name="random", rng=rng)
    greedy_result = _run_episode(greedy_env, policy_name="greedy", rng=rng)

    report = f"""# Environment Smoke Test

## Configuration
- Horizon checked (max steps): 120
- Topology source: artifacts/topology/topology_dev.jsonl
- Decision mode: per-packet with Top-K masked actions

## Random Policy
- Steps: {int(random_result["steps"])}
- Generated packets: {int(random_result["generated"])}
- Delivered packets: {int(random_result["delivered"])}
- Dropped packets: {int(random_result["dropped"])}
- PDR: {random_result["pdr"]:.4f}
- Drop ratio: {random_result["drop_ratio"]:.4f}
- Illegal action rate: {random_result["illegal_rate"]:.4f}
- Avg queue occupancy(total): {random_result["avg_queue_total"]:.2f}

## Greedy Policy
- Steps: {int(greedy_result["steps"])}
- Generated packets: {int(greedy_result["generated"])}
- Delivered packets: {int(greedy_result["delivered"])}
- Dropped packets: {int(greedy_result["dropped"])}
- PDR: {greedy_result["pdr"]:.4f}
- Drop ratio: {greedy_result["drop_ratio"]:.4f}
- Illegal action rate: {greedy_result["illegal_rate"]:.4f}
- Avg queue occupancy(total): {greedy_result["avg_queue_total"]:.2f}

## Quick Check
- Environment stable run: {"yes" if random_result["steps"] > 0 and greedy_result["steps"] > 0 else "no"}
- Greedy better than random by PDR: {"yes" if greedy_result["pdr"] >= random_result["pdr"] else "no"}
"""
    report_path = project_root / "reports" / "env_smoke_test.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    print("Environment smoke test finished.")
    print(f"report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

