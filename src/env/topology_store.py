from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


@dataclass(frozen=True)
class EdgeAttr:
    u: int
    v: int
    distance_km: float
    propagation_delay_ms: float
    snr_db: float
    capacity_mbps: float


@dataclass(frozen=True)
class NodeState:
    node_id: int
    plane_id: int
    slot_id: int
    position_km: Tuple[float, float, float]
    velocity_km_s: Tuple[float, float, float]


@dataclass(frozen=True)
class Snapshot:
    time_s: int
    nodes: Dict[int, NodeState]
    edges: List[EdgeAttr]
    neighbors: Dict[int, List[int]]
    edge_lookup: Dict[Tuple[int, int], EdgeAttr]


class TopologyStore:
    def __init__(self, snapshots: List[Snapshot]) -> None:
        if not snapshots:
            raise ValueError("TopologyStore requires at least one snapshot")
        self._snapshots = snapshots
        self.num_nodes = len(snapshots[0].nodes)

    @property
    def total_slices(self) -> int:
        return len(self._snapshots)

    def get(self, index: int) -> Snapshot:
        return self._snapshots[index]

    @classmethod
    def from_jsonl(cls, path: Path) -> "TopologyStore":
        snapshots: List[Snapshot] = []
        with path.open("r", encoding="utf-8") as fp:
            for line in fp:
                row = json.loads(line)
                nodes = {
                    int(n["id"]): NodeState(
                        node_id=int(n["id"]),
                        plane_id=int(n["plane_id"]),
                        slot_id=int(n["slot_id"]),
                        position_km=tuple(n["position_km"]),
                        velocity_km_s=tuple(n["velocity_km_s"]),
                    )
                    for n in row["nodes"]
                }
                edges: List[EdgeAttr] = []
                neighbors: Dict[int, List[int]] = {node_id: [] for node_id in nodes}
                edge_lookup: Dict[Tuple[int, int], EdgeAttr] = {}

                for e in row["edges"]:
                    attr = EdgeAttr(
                        u=int(e["u"]),
                        v=int(e["v"]),
                        distance_km=float(e["distance_km"]),
                        propagation_delay_ms=float(e["propagation_delay_ms"]),
                        snr_db=float(e["snr_db"]),
                        capacity_mbps=float(e["capacity_mbps"]),
                    )
                    edges.append(attr)
                    neighbors[attr.u].append(attr.v)
                    neighbors[attr.v].append(attr.u)
                    edge_lookup[(attr.u, attr.v)] = attr
                    edge_lookup[(attr.v, attr.u)] = attr

                snapshots.append(
                    Snapshot(
                        time_s=int(row["time_s"]),
                        nodes=nodes,
                        edges=edges,
                        neighbors=neighbors,
                        edge_lookup=edge_lookup,
                    )
                )
        return cls(snapshots)

    def iter_snapshots(self) -> Iterable[Snapshot]:
        return iter(self._snapshots)

