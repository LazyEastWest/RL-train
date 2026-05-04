from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Set, Tuple

from .link_model import LinkBudgetConfig, compute_link_attributes
from .orbit_propagator import OrbitConfig, generate_constellation_states
from .visibility import build_neighbor_map, build_visible_edges


def _load_yaml(path: Path) -> Dict[str, Any]:
    try:
        import yaml  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "PyYAML is required to load config files. Install with: pip install pyyaml"
        ) from exc

    with path.open("r", encoding="utf-8") as fp:
        data = yaml.safe_load(fp)
    if not isinstance(data, dict):
        raise ValueError(f"YAML at {path} must parse to a dictionary")
    return data


def _connected_components(total_nodes: int, edges: Iterable[Tuple[int, int]]) -> int:
    neighbors = build_neighbor_map(edges, total_nodes)
    unseen: Set[int] = set(range(total_nodes))
    count = 0

    while unseen:
        count += 1
        start = unseen.pop()
        stack = [start]
        while stack:
            node = stack.pop()
            for nxt in neighbors[node]:
                if nxt in unseen:
                    unseen.remove(nxt)
                    stack.append(nxt)
    return count


def _edge_switch_rate(prev_edges: Set[Tuple[int, int]], cur_edges: Set[Tuple[int, int]]) -> float:
    if not prev_edges and not cur_edges:
        return 0.0
    changed = len(prev_edges.symmetric_difference(cur_edges))
    base = max(len(prev_edges.union(cur_edges)), 1)
    return changed / base


def _orbit_config_from_yaml(data: Dict[str, Any]) -> OrbitConfig:
    c = data["constellation"]
    e = data["earth"]
    return OrbitConfig(
        total_satellites=int(c["total_satellites"]),
        orbital_planes=int(c["orbital_planes"]),
        sats_per_plane=int(c["sats_per_plane"]),
        phase_factor_f=int(c["phase_factor_f"]),
        altitude_km=float(c["altitude_km"]),
        inclination_deg=float(c["inclination_deg"]),
        earth_radius_km=float(e["radius_km"]),
        mu_km3_s2=float(e["mu_km3_s2"]),
    )


def _link_budget_from_yaml(data: Dict[str, Any]) -> LinkBudgetConfig:
    m = data["link_model"]
    return LinkBudgetConfig(
        frequency_hz=float(m["frequency_hz"]),
        bandwidth_hz=float(m["bandwidth_hz"]),
        tx_power_dbm=float(m["tx_power_dbm"]),
        tx_gain_dbi=float(m["tx_gain_dbi"]),
        rx_gain_dbi=float(m["rx_gain_dbi"]),
        noise_figure_db=float(m["noise_figure_db"]),
        system_loss_db=float(m["system_loss_db"]),
        propagation_speed_km_s=float(m["propagation_speed_km_s"]),
    )


def generate_topology_sequence(constellation_cfg: Dict[str, Any]) -> Dict[str, Any]:
    orbit_cfg = _orbit_config_from_yaml(constellation_cfg)
    link_cfg = _link_budget_from_yaml(constellation_cfg)

    t_step_s = int(constellation_cfg["time"]["time_step_s"])
    t_sim_s = int(constellation_cfg["time"]["simulation_horizon_s"])
    d_max_km = float(constellation_cfg["visibility"]["max_link_distance_km"])
    los_required = bool(constellation_cfg["visibility"]["los_required"])

    snapshots: List[Dict[str, Any]] = []
    prev_edge_set: Set[Tuple[int, int]] = set()
    switch_rates: List[float] = []
    avg_degrees: List[float] = []
    component_counts: List[int] = []

    for time_s in range(0, t_sim_s, t_step_s):
        states = generate_constellation_states(orbit_cfg, time_s)
        positions = {s.sat_id: s.position_km for s in states}
        edges = build_visible_edges(
            states,
            d_max_km=d_max_km,
            los_required=los_required,
            earth_radius_km=orbit_cfg.earth_radius_km,
        )

        edge_items: List[Dict[str, Any]] = []
        for u, v in edges:
            attrs = compute_link_attributes(positions[u], positions[v], cfg=link_cfg)
            edge_items.append({"u": u, "v": v, **attrs})

        edge_set = set(edges)
        if time_s == 0:
            switch_rate = 0.0
        else:
            switch_rate = _edge_switch_rate(prev_edge_set, edge_set)
        prev_edge_set = edge_set
        switch_rates.append(switch_rate)

        neighbors = build_neighbor_map(edges, orbit_cfg.total_satellites)
        avg_deg = mean(len(v) for v in neighbors.values())
        avg_degrees.append(avg_deg)
        components = _connected_components(orbit_cfg.total_satellites, edges)
        component_counts.append(components)

        snapshots.append(
            {
                "time_s": time_s,
                "nodes": [
                    {
                        "id": s.sat_id,
                        "plane_id": s.plane_id,
                        "slot_id": s.slot_id,
                        "position_km": list(s.position_km),
                        "velocity_km_s": list(s.velocity_km_s),
                    }
                    for s in states
                ],
                "edges": edge_items,
                "metrics": {
                    "avg_degree": avg_deg,
                    "connected_components": components,
                    "edge_switch_rate": switch_rate,
                },
            }
        )

    summary = {
        "time_slices": len(snapshots),
        "avg_degree_mean": mean(avg_degrees) if avg_degrees else 0.0,
        "avg_degree_min": min(avg_degrees) if avg_degrees else 0.0,
        "avg_degree_max": max(avg_degrees) if avg_degrees else 0.0,
        "components_max": max(component_counts) if component_counts else 0,
        "switch_rate_mean": mean(switch_rates) if switch_rates else 0.0,
        "switch_rate_max": max(switch_rates) if switch_rates else 0.0,
    }

    return {"snapshots": snapshots, "summary": summary}


def write_topology_outputs(
    sequence: Dict[str, Any],
    jsonl_path: Path,
    npz_path: Path,
    report_path: Path,
) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with jsonl_path.open("w", encoding="utf-8") as fp:
        for snapshot in sequence["snapshots"]:
            fp.write(json.dumps(snapshot, ensure_ascii=False) + "\n")

    try:
        import numpy as np  # type: ignore
    except ImportError:
        npz_note = "NumPy not installed; NPZ output skipped."
    else:
        times = np.array([s["time_s"] for s in sequence["snapshots"]], dtype=int)
        edge_counts = np.array([len(s["edges"]) for s in sequence["snapshots"]], dtype=int)
        avg_degree = np.array(
            [s["metrics"]["avg_degree"] for s in sequence["snapshots"]],
            dtype=float,
        )
        components = np.array(
            [s["metrics"]["connected_components"] for s in sequence["snapshots"]],
            dtype=int,
        )
        switch_rate = np.array(
            [s["metrics"]["edge_switch_rate"] for s in sequence["snapshots"]],
            dtype=float,
        )
        np.savez_compressed(
            npz_path,
            times=times,
            edge_counts=edge_counts,
            avg_degree=avg_degree,
            components=components,
            switch_rate=switch_rate,
        )
        npz_note = "NPZ output generated."

    summary = sequence["summary"]
    report = f"""# Topology QC Report

- Time slices: {summary["time_slices"]}
- Mean degree: {summary["avg_degree_mean"]:.3f}
- Min degree: {summary["avg_degree_min"]:.3f}
- Max degree: {summary["avg_degree_max"]:.3f}
- Max connected components: {summary["components_max"]}
- Mean edge switch rate: {summary["switch_rate_mean"]:.3f}
- Max edge switch rate: {summary["switch_rate_max"]:.3f}
- NPZ status: {npz_note}

## Heuristic checks
- Connectivity target: mostly 1 component
- Degree target: avoid long-term below 2
- Switching target: smooth temporal changes without persistent spikes
"""
    report_path.write_text(report, encoding="utf-8")


def run_default_pipeline(project_root: Path) -> Dict[str, Any]:
    constellation_cfg = _load_yaml(project_root / "config" / "constellation.yaml")
    sequence = generate_topology_sequence(constellation_cfg)

    write_topology_outputs(
        sequence=sequence,
        jsonl_path=project_root / "artifacts" / "topology" / "topology_dev.jsonl",
        npz_path=project_root / "artifacts" / "topology" / "topology_train.npz",
        report_path=project_root / "reports" / "topology_qc.md",
    )
    return sequence["summary"]

