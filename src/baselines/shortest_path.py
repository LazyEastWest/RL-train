from __future__ import annotations

from typing import Dict, List

from src.env.topology_store import Snapshot
from .utils import decode_destination_id, shortest_delay_distance, valid_candidates


def choose_actions_shortest_path(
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
        best_cost = float("inf")
        for idx, candidate in options:
            edge = snapshot.edge_lookup.get((node_id, candidate))
            if edge is None:
                continue
            down_cost = shortest_delay_distance(snapshot, candidate, dst)
            total_cost = edge.propagation_delay_ms + down_cost
            if total_cost < best_cost:
                best_cost = total_cost
                best_idx = idx
        actions[node_id] = best_idx
    return actions

