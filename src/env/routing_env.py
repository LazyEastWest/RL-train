from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
import random
from typing import Deque, Dict, List, Optional, Set, Tuple

from .observation_builder import build_observation_for_node
from .reward import RewardWeights, RunningNorm, compute_weighted_reward
from .termination import TerminationState, should_terminate
from .topology_store import Snapshot, TopologyStore


@dataclass
class Packet:
    packet_id: int
    src: int
    dst: int
    birth_time_s: int
    current_node: int
    hop_count: int = 0
    visited_edges: Set[Tuple[int, int]] = field(default_factory=set)
    path_delay_ms: float = 0.0


class RoutingEnv:
    def __init__(
        self,
        topology_store: TopologyStore,
        time_step_s: int = 10,
        sim_horizon_s: int = 6000,
        top_k: int = 6,
        queue_capacity_packets: int = 200,
        baseline_rate_pkt_per_s_per_source: float = 5.0,
        burst_multiplier: float = 5.0,
        burst_duration_s: int = 90,
        burst_period_s: int = 600,
        burst_period_jitter_ratio: float = 0.10,
        packet_injection_scale: float = 0.02,
        seed: int = 11,
        reward_weights: Optional[RewardWeights] = None,
        include_queue_feature: bool = True,
    ) -> None:
        self.topology = topology_store
        self.time_step_s = time_step_s
        self.sim_horizon_s = sim_horizon_s
        self.top_k = top_k
        self.queue_capacity_packets = queue_capacity_packets
        self.baseline_rate = baseline_rate_pkt_per_s_per_source
        self.burst_multiplier = burst_multiplier
        self.burst_duration_s = burst_duration_s
        self.burst_period_s = burst_period_s
        self.burst_period_jitter_ratio = burst_period_jitter_ratio
        self.packet_injection_scale = packet_injection_scale
        self.rand = random.Random(seed)
        self.include_queue_feature = include_queue_feature

        self.weights = reward_weights or RewardWeights(
            goal=5.0,
            delay=-1.0,
            loss=-2.0,
            loop=-1.5,
            progress=0.8,
        )
        self.reward_norm = RunningNorm()

        self.num_nodes = topology_store.num_nodes
        self.queues: Dict[int, Deque[Packet]] = {}
        self.packet_counter = 0
        self.snapshot_idx = 0
        self.time_s = 0
        self.done = False
        self.term_state = TerminationState()
        self.delivered_packets = 0
        self.dropped_packets = 0
        self.total_generated_packets = 0
        self.delivered_bytes_total = 0
        self.delivered_delay_ms: List[float] = []

        self._next_burst_anchor = self.burst_period_s

    @classmethod
    def from_project_root(
        cls,
        project_root: Path,
        seed: int = 11,
        reward_weight_overrides: Optional[Dict[str, float]] = None,
        include_queue_feature: bool = True,
    ) -> "RoutingEnv":
        import yaml  # type: ignore

        with (project_root / "config" / "constellation.yaml").open("r", encoding="utf-8") as fp:
            constellation = yaml.safe_load(fp)
        with (project_root / "config" / "traffic.yaml").open("r", encoding="utf-8") as fp:
            traffic = yaml.safe_load(fp)
        with (project_root / "config" / "train.yaml").open("r", encoding="utf-8") as fp:
            train = yaml.safe_load(fp)

        topology = TopologyStore.from_jsonl(project_root / "artifacts" / "topology" / "topology_dev.jsonl")
        rw = train["reward"]["weights"]
        if reward_weight_overrides:
            rw = {**rw, **reward_weight_overrides}
        return cls(
            topology_store=topology,
            time_step_s=int(constellation["time"]["time_step_s"]),
            sim_horizon_s=int(constellation["time"]["simulation_horizon_s"]),
            top_k=6,
            queue_capacity_packets=int(traffic["queue"]["queue_capacity_packets"]),
            baseline_rate_pkt_per_s_per_source=float(
                traffic["arrival"]["baseline_rate_pkt_per_s_per_source"]
            ),
            burst_multiplier=float(traffic["arrival"]["burst_multiplier"]),
            burst_duration_s=int(traffic["arrival"]["burst_duration_s"]),
            burst_period_s=int(traffic["arrival"]["burst_period_s"]),
            burst_period_jitter_ratio=float(traffic["arrival"]["burst_period_jitter_ratio"]),
            packet_injection_scale=0.02,
            seed=seed,
            reward_weights=RewardWeights(
                goal=float(rw["goal"]),
                delay=float(rw["delay"]),
                loss=float(rw["loss"]),
                loop=float(rw["loop"]),
                progress=float(rw["progress"]),
            ),
            include_queue_feature=include_queue_feature,
        )

    def reset(self) -> Dict[int, Dict[str, List[float]]]:
        self.queues = {node_id: deque() for node_id in range(self.num_nodes)}
        self.packet_counter = 0
        self.snapshot_idx = 0
        self.time_s = 0
        self.done = False
        self.term_state = TerminationState()
        self.delivered_packets = 0
        self.dropped_packets = 0
        self.total_generated_packets = 0
        self.delivered_bytes_total = 0
        self.delivered_delay_ms = []
        self.reward_norm = RunningNorm()
        self._next_burst_anchor = self.burst_period_s

        self._inject_packets(self._current_snapshot())
        return self._build_observations()

    def _current_snapshot(self) -> Snapshot:
        return self.topology.get(self.snapshot_idx)

    def current_snapshot(self) -> Snapshot:
        return self._current_snapshot()

    def _in_burst_window(self) -> bool:
        cycle_pos = self.time_s % max(self.burst_period_s, 1)
        return cycle_pos < self.burst_duration_s

    def _sample_next_burst_period(self) -> int:
        jitter = self.rand.uniform(-self.burst_period_jitter_ratio, self.burst_period_jitter_ratio)
        return max(1, int(self.burst_period_s * (1.0 + jitter)))

    def _effective_rate(self) -> float:
        rate = self.baseline_rate
        if self.time_s >= self._next_burst_anchor:
            self._next_burst_anchor += self._sample_next_burst_period()
        if self._in_burst_window():
            rate *= self.burst_multiplier
        return rate * self.packet_injection_scale

    def _inject_packets(self, snapshot: Snapshot) -> None:
        rate = self._effective_rate()
        expected_per_node = max(rate * self.time_step_s, 0.0)
        base_count = int(expected_per_node)
        residual = expected_per_node - base_count

        for src in range(self.num_nodes):
            count = base_count + (1 if self.rand.random() < residual else 0)
            for _ in range(count):
                dst = self.rand.randrange(self.num_nodes)
                while dst == src:
                    dst = self.rand.randrange(self.num_nodes)
                packet = Packet(
                    packet_id=self.packet_counter,
                    src=src,
                    dst=dst,
                    birth_time_s=snapshot.time_s,
                    current_node=src,
                )
                self.packet_counter += 1
                self.total_generated_packets += 1
                queue = self.queues[src]
                if len(queue) < self.queue_capacity_packets:
                    queue.append(packet)
                else:
                    self.dropped_packets += 1

    def _node_distance_to_dst(self, snapshot: Snapshot, node_id: int, dst_id: int) -> float:
        pos_n = snapshot.nodes[node_id].position_km
        pos_d = snapshot.nodes[dst_id].position_km
        dx = pos_n[0] - pos_d[0]
        dy = pos_n[1] - pos_d[1]
        dz = pos_n[2] - pos_d[2]
        return (dx * dx + dy * dy + dz * dz) ** 0.5

    def _build_observations(self) -> Dict[int, Dict[str, List[float]]]:
        snapshot = self._current_snapshot()
        queue_lengths = {node: len(q) for node, q in self.queues.items()}
        observations: Dict[int, Dict[str, List[float]]] = {}
        for node_id in range(self.num_nodes):
            if self.queues[node_id]:
                dst_id = self.queues[node_id][0].dst
            else:
                dst_id = node_id
            observations[node_id] = build_observation_for_node(
                snapshot=snapshot,
                node_id=node_id,
                dst_id=dst_id,
                queue_len=queue_lengths[node_id],
                neighbor_queue_len=queue_lengths,
                top_k=self.top_k,
                num_nodes=self.num_nodes,
                include_queue_feature=self.include_queue_feature,
            )
        return observations

    def step(
        self,
        actions: Dict[int, int],
    ) -> Tuple[Dict[int, Dict[str, List[float]]], Dict[int, float], bool, Dict[str, float]]:
        if self.done:
            raise RuntimeError("Cannot call step() on a finished episode. Call reset() first.")

        snapshot = self._current_snapshot()
        rewards: Dict[int, float] = {node: 0.0 for node in range(self.num_nodes)}
        forwarded_packets = 0
        delivered_this_step = 0
        dropped_this_step = 0
        illegal_action_count = 0

        for node_id in range(self.num_nodes):
            queue = self.queues[node_id]
            if not queue:
                continue

            packet = queue.popleft()
            obs = build_observation_for_node(
                snapshot=snapshot,
                node_id=node_id,
                dst_id=packet.dst,
                queue_len=len(queue) + 1,
                neighbor_queue_len={nid: len(q) for nid, q in self.queues.items()},
                top_k=self.top_k,
                num_nodes=self.num_nodes,
                include_queue_feature=self.include_queue_feature,
            )
            mask = [int(v) for v in obs["action_mask"]]
            candidates = [int(v) for v in obs["candidates"]]
            chosen_idx = actions.get(node_id, -1)

            components = {
                "goal": 0.0,
                "delay": 1.0,
                "loss": 0.0,
                "loop": 0.0,
                "progress": 0.0,
            }

            valid = 0 <= chosen_idx < len(candidates) and mask[chosen_idx] == 1
            if not valid:
                illegal_action_count += 1
                queue.appendleft(packet)  # hold and retry next slice
                raw_reward = compute_weighted_reward(components, self.weights)
                self.reward_norm.update(raw_reward)
                rewards[node_id] += self.reward_norm.normalize(raw_reward)
                continue

            next_hop = candidates[chosen_idx]
            prev_dist = self._node_distance_to_dst(snapshot, node_id, packet.dst)
            next_dist = self._node_distance_to_dst(snapshot, next_hop, packet.dst)
            edge = (node_id, next_hop)

            if edge in packet.visited_edges:
                components["loop"] = 1.0
            packet.visited_edges.add(edge)

            if next_dist < prev_dist:
                components["progress"] = 1.0

            packet.current_node = next_hop
            packet.hop_count += 1
            if (node_id, next_hop) in snapshot.edge_lookup:
                packet.path_delay_ms += snapshot.edge_lookup[(node_id, next_hop)].propagation_delay_ms
            forwarded_packets += 1

            if next_hop == packet.dst:
                components["goal"] = 1.0
                delivered_this_step += 1
                self.delivered_packets += 1
                self.delivered_bytes_total += 1200
                e2e_ms = max((self.time_s - packet.birth_time_s) * 1000.0 + packet.path_delay_ms, 0.0)
                self.delivered_delay_ms.append(e2e_ms)
            else:
                next_queue = self.queues[next_hop]
                if len(next_queue) < self.queue_capacity_packets:
                    next_queue.append(packet)
                else:
                    components["loss"] = 1.0
                    dropped_this_step += 1
                    self.dropped_packets += 1

            raw_reward = compute_weighted_reward(components, self.weights)
            self.reward_norm.update(raw_reward)
            rewards[node_id] += self.reward_norm.normalize(raw_reward)

        self.time_s += self.time_step_s
        self.snapshot_idx = min(self.snapshot_idx + 1, self.topology.total_slices - 1)
        self._inject_packets(self._current_snapshot())

        all_delivered = sum(len(q) for q in self.queues.values()) == 0
        self.done = should_terminate(
            all_delivered=all_delivered,
            current_time_s=self.time_s,
            sim_horizon_s=self.sim_horizon_s,
            forwarded_packets=forwarded_packets,
            state=self.term_state,
            no_progress_limit=30,
        )

        if self.delivered_delay_ms:
            sorted_delays = sorted(self.delivered_delay_ms)
            p95_idx = int(0.95 * (len(sorted_delays) - 1))
            p95_delay_ms = sorted_delays[p95_idx]
            mean_delay_ms = sum(sorted_delays) / len(sorted_delays)
        else:
            p95_delay_ms = 0.0
            mean_delay_ms = 0.0

        elapsed_s = max(self.time_s, 1)
        throughput_mbps = (self.delivered_bytes_total * 8.0) / (elapsed_s * 1e6)

        info = {
            "time_s": float(self.time_s),
            "forwarded_packets": float(forwarded_packets),
            "delivered_packets_total": float(self.delivered_packets),
            "dropped_packets_total": float(self.dropped_packets),
            "generated_packets_total": float(self.total_generated_packets),
            "delivered_this_step": float(delivered_this_step),
            "dropped_this_step": float(dropped_this_step),
            "illegal_action_count": float(illegal_action_count),
            "queue_occupancy_total": float(sum(len(q) for q in self.queues.values())),
            "mean_delay_ms": float(mean_delay_ms),
            "p95_delay_ms": float(p95_delay_ms),
            "throughput_mbps": float(throughput_mbps),
        }
        return self._build_observations(), rewards, self.done, info

