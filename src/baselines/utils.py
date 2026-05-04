from __future__ import annotations

from collections import deque
import heapq
from typing import Dict, List, Tuple

from src.env.topology_store import Snapshot


def decode_destination_id(node_obs: Dict[str, List[float]], num_nodes: int) -> int:
    return int(round(node_obs["self"][1] * max(num_nodes - 1, 1)))


def valid_candidates(node_obs: Dict[str, List[float]]) -> List[Tuple[int, int]]:
    mask = [int(v) for v in node_obs["action_mask"]]
    candidates = [int(v) for v in node_obs["candidates"]]
    return [(idx, candidates[idx]) for idx, m in enumerate(mask) if m == 1 and candidates[idx] >= 0]


def shortest_hop_distance(snapshot: Snapshot, src: int, dst: int) -> int:
    if src == dst:
        return 0
    q = deque([(src, 0)])
    seen = {src}
    while q:
        node, depth = q.popleft()
        for nxt in snapshot.neighbors.get(node, []):
            if nxt == dst:
                return depth + 1
            if nxt in seen:
                continue
            seen.add(nxt)
            q.append((nxt, depth + 1))
    return 10**9


def shortest_delay_distance(snapshot: Snapshot, src: int, dst: int) -> float:
    if src == dst:
        return 0.0
    heap: List[Tuple[float, int]] = [(0.0, src)]
    best: Dict[int, float] = {src: 0.0}
    while heap:
        cur_cost, node = heapq.heappop(heap)
        if node == dst:
            return cur_cost
        if cur_cost > best.get(node, float("inf")):
            continue
        for nxt in snapshot.neighbors.get(node, []):
            edge = snapshot.edge_lookup.get((node, nxt))
            if edge is None:
                continue
            cand = cur_cost + edge.propagation_delay_ms
            if cand < best.get(nxt, float("inf")):
                best[nxt] = cand
                heapq.heappush(heap, (cand, nxt))
    return float("inf")

