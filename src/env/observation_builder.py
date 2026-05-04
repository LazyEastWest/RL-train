from __future__ import annotations

from typing import Dict, List

from .action_mask import build_topk_mask
from .topology_store import Snapshot


def build_observation_for_node(
    snapshot: Snapshot,
    node_id: int,
    dst_id: int,
    queue_len: int,
    neighbor_queue_len: Dict[int, int],
    top_k: int,
    num_nodes: int,
    include_queue_feature: bool = True,
) -> Dict[str, List[float]]:
    action_mask = build_topk_mask(snapshot, node_id=node_id, top_k=top_k)
    node_state = snapshot.nodes[node_id]
    dst_state = snapshot.nodes[dst_id]

    queue_self = queue_len / 200.0 if include_queue_feature else 0.0
    self_features = [
        node_id / max(num_nodes - 1, 1),
        dst_id / max(num_nodes - 1, 1),
        queue_self,
        snapshot.time_s / 6000.0,
        node_state.position_km[0] / 8000.0,
        node_state.position_km[1] / 8000.0,
        node_state.position_km[2] / 8000.0,
    ]

    destination_features = [
        dst_state.position_km[0] / 8000.0,
        dst_state.position_km[1] / 8000.0,
        dst_state.position_km[2] / 8000.0,
    ]

    neighbor_features: List[float] = []
    for nbr in action_mask.candidates:
        if nbr == -1:
            neighbor_features.extend([0.0, 0.0, 0.0, 0.0])
            continue
        link = snapshot.edge_lookup[(node_id, nbr)]
        nbr_queue = neighbor_queue_len.get(nbr, 0) / 200.0 if include_queue_feature else 0.0
        neighbor_features.extend(
            [
                nbr / max(num_nodes - 1, 1),
                link.propagation_delay_ms / 100.0,
                link.snr_db / 50.0,
                nbr_queue,
            ]
        )

    return {
        "self": self_features,
        "destination": destination_features,
        "neighbors": neighbor_features,
        "action_mask": [float(v) for v in action_mask.mask],
        "candidates": [float(v) for v in action_mask.candidates],
    }

