from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch


@dataclass
class Transition:
    obs: torch.Tensor
    global_state: torch.Tensor
    action: torch.Tensor
    log_prob: torch.Tensor
    value: torch.Tensor
    reward: torch.Tensor
    done: torch.Tensor
    action_mask: torch.Tensor


class RolloutBuffer:
    def __init__(self) -> None:
        self.data: List[Transition] = []
        self.advantages: torch.Tensor | None = None
        self.returns: torch.Tensor | None = None

    def add(self, transition: Transition) -> None:
        self.data.append(transition)

    def clear(self) -> None:
        self.data.clear()
        self.advantages = None
        self.returns = None

    def __len__(self) -> int:
        return len(self.data)

    def compute_gae(self, gamma: float, gae_lambda: float) -> None:
        if not self.data:
            self.advantages = torch.zeros(0)
            self.returns = torch.zeros(0)
            return

        rewards = torch.stack([t.reward for t in self.data]).squeeze(-1)
        values = torch.stack([t.value for t in self.data]).squeeze(-1)
        dones = torch.stack([t.done for t in self.data]).squeeze(-1)

        advantages = torch.zeros_like(rewards)
        last_adv = torch.tensor(0.0, dtype=rewards.dtype, device=rewards.device)
        next_value = torch.tensor(0.0, dtype=values.dtype, device=values.device)
        for t in reversed(range(len(self.data))):
            non_terminal = 1.0 - dones[t]
            delta = rewards[t] + gamma * next_value * non_terminal - values[t]
            last_adv = delta + gamma * gae_lambda * non_terminal * last_adv
            advantages[t] = last_adv
            next_value = values[t]

        returns = advantages + values
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        self.advantages = advantages
        self.returns = returns

    def as_tensors(self) -> dict[str, torch.Tensor]:
        if self.advantages is None or self.returns is None:
            raise RuntimeError("Call compute_gae() before requesting tensor batch.")
        return {
            "obs": torch.stack([t.obs for t in self.data]),
            "global_state": torch.stack([t.global_state for t in self.data]),
            "action": torch.stack([t.action for t in self.data]).long(),
            "old_log_prob": torch.stack([t.log_prob for t in self.data]),
            "old_value": torch.stack([t.value for t in self.data]),
            "reward": torch.stack([t.reward for t in self.data]),
            "done": torch.stack([t.done for t in self.data]),
            "action_mask": torch.stack([t.action_mask for t in self.data]),
            "advantages": self.advantages,
            "returns": self.returns,
        }

