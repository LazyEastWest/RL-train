from __future__ import annotations

from typing import Dict, List

from src.env.topology_store import Snapshot
from .utils import decode_destination_id, shortest_hop_distance, valid_candidates


def choose_actions_min_hop(
    obs: Dict[int, Dict[str, List[float]]],
    snapshot: Snapshot,
    num_nodes: int,
) -> Dict[int, int]:
    actions: Dict[int, int] = {}
    for node_id, node_obs in obs.items():
        dst = decode_destination_id(node_obs, num_nodes)
        options = valid_candidates(node_obs)
        if not options:
            continue
        best_idx = options[0][0]
        best_hops = 10**9
        for idx, candidate in options:
            hops = shortest_hop_distance(snapshot, candidate, dst)
            if hops < best_hops:
                best_hops = hops
                best_idx = idx
        actions[node_id] = best_idx
    return actions

