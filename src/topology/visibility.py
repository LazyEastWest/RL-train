from __future__ import annotations

import math
from typing import Dict, Iterable, List, Set, Tuple

from .orbit_propagator import SatelliteState


def distance_km(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return math.dist(a, b)


def _dot(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _sub(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _scale(a: Tuple[float, float, float], k: float) -> Tuple[float, float, float]:
    return (a[0] * k, a[1] * k, a[2] * k)


def _norm(a: Tuple[float, float, float]) -> float:
    return math.sqrt(_dot(a, a))


def has_line_of_sight(
    pos_a: Tuple[float, float, float],
    pos_b: Tuple[float, float, float],
    earth_radius_km: float = 6371.0,
) -> bool:
    # Segment minimum distance to origin must be greater than Earth radius.
    seg = _sub(pos_b, pos_a)
    seg_len_sq = _dot(seg, seg)
    if seg_len_sq == 0.0:
        return False

    t = -_dot(pos_a, seg) / seg_len_sq
    t_clamped = max(0.0, min(1.0, t))
    closest = _sub(pos_a, _scale(seg, -t_clamped))
    min_dist = _norm(closest)
    return min_dist > earth_radius_km


def is_visible_link(
    pos_a: Tuple[float, float, float],
    pos_b: Tuple[float, float, float],
    d_max_km: float,
    los_required: bool = True,
    earth_radius_km: float = 6371.0,
) -> bool:
    d = distance_km(pos_a, pos_b)
    if d > d_max_km:
        return False
    if los_required and not has_line_of_sight(pos_a, pos_b, earth_radius_km):
        return False
    return True


def build_visible_edges(
    states: Iterable[SatelliteState],
    d_max_km: float,
    los_required: bool = True,
    earth_radius_km: float = 6371.0,
) -> List[Tuple[int, int]]:
    sats = list(states)
    edges: List[Tuple[int, int]] = []
    for i in range(len(sats)):
        for j in range(i + 1, len(sats)):
            if is_visible_link(
                sats[i].position_km,
                sats[j].position_km,
                d_max_km=d_max_km,
                los_required=los_required,
                earth_radius_km=earth_radius_km,
            ):
                edges.append((sats[i].sat_id, sats[j].sat_id))
    return edges


def build_neighbor_map(edges: Iterable[Tuple[int, int]], total_nodes: int) -> Dict[int, Set[int]]:
    neighbors: Dict[int, Set[int]] = {node: set() for node in range(total_nodes)}
    for u, v in edges:
        neighbors[u].add(v)
        neighbors[v].add(u)
    return neighbors

