from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict


@dataclass
class RunningNorm:
    mean: float = 0.0
    var: float = 1.0
    count: int = 0

    def update(self, value: float) -> None:
        self.count += 1
        if self.count == 1:
            self.mean = value
            self.var = 1.0
            return
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        # Welford-like update for running variance estimate.
        self.var = ((self.count - 2) * self.var + delta * delta2) / max(self.count - 1, 1)

    def normalize(self, value: float) -> float:
        std = math.sqrt(max(self.var, 1e-6))
        return (value - self.mean) / std


@dataclass(frozen=True)
class RewardWeights:
    goal: float
    delay: float
    loss: float
    loop: float
    progress: float


def compute_weighted_reward(
    components: Dict[str, float],
    weights: RewardWeights,
) -> float:
    return (
        weights.goal * components.get("goal", 0.0)
        + weights.delay * components.get("delay", 0.0)
        + weights.loss * components.get("loss", 0.0)
        + weights.loop * components.get("loop", 0.0)
        + weights.progress * components.get("progress", 0.0)
    )

