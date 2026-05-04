from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .topology_store import Snapshot


@dataclass(frozen=True)
class ActionMask:
    candidates: List[int]
    mask: List[int]


def build_topk_mask(snapshot: Snapshot, node_id: int, top_k: int) -> ActionMask:
    neighbors = snapshot.neighbors.get(node_id, [])
    ranked = sorted(
        neighbors,
        key=lambda nbr: snapshot.edge_lookup[(node_id, nbr)].propagation_delay_ms,
    )
    selected = ranked[:top_k]

    if len(selected) < top_k:
        selected = selected + [-1] * (top_k - len(selected))

    mask = [1 if c != -1 else 0 for c in selected]
    return ActionMask(candidates=selected, mask=mask)

