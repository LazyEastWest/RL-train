from __future__ import annotations

from typing import Dict, List


def choose_actions_load_aware(
    obs: Dict[int, Dict[str, List[float]]],
) -> Dict[int, int]:
    actions: Dict[int, int] = {}
    for node_id, node_obs in obs.items():
        mask = [int(v) for v in node_obs["action_mask"]]
        neighbors = node_obs["neighbors"]
        best_idx = None
        best_score = float("inf")
        for idx, m in enumerate(mask):
            if m != 1:
                continue
            base = idx * 4
            delay_norm = neighbors[base + 1]
            snr_norm = neighbors[base + 2]
            queue_norm = neighbors[base + 3]
            # Lower is better; prioritize low delay and low queue, mildly reward better SNR.
            score = 0.6 * delay_norm + 0.4 * queue_norm - 0.2 * snr_norm
            if score < best_score:
                best_score = score
                best_idx = idx
        if best_idx is not None:
            actions[node_id] = best_idx
    return actions

