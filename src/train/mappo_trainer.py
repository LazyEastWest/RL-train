from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
import csv
import random

import torch
import torch.nn as nn
import torch.optim as optim
import yaml

from src.env.routing_env import RoutingEnv
from .losses import (
    masked_categorical_log_prob_entropy,
    ppo_clipped_policy_loss,
    value_function_loss,
)
from .rollout_buffer import RolloutBuffer, Transition


def _to_tensor(values: List[float], device: torch.device) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float32, device=device)


def _flatten_obs(obs_node: Dict[str, List[float]]) -> torch.Tensor:
    return torch.tensor(
        obs_node["self"] + obs_node["destination"] + obs_node["neighbors"],
        dtype=torch.float32,
    )


def _global_state_from_obs(obs_dict: Dict[int, Dict[str, List[float]]]) -> torch.Tensor:
    # Fixed-length pooled global features for centralized critic.
    self_mat = torch.tensor([obs["self"] for obs in obs_dict.values()], dtype=torch.float32)
    dst_mat = torch.tensor([obs["destination"] for obs in obs_dict.values()], dtype=torch.float32)
    nbr_mat = torch.tensor([obs["neighbors"] for obs in obs_dict.values()], dtype=torch.float32)
    pooled = torch.cat(
        [
            self_mat.mean(dim=0),
            self_mat.std(dim=0, unbiased=False),
            dst_mat.mean(dim=0),
            nbr_mat.mean(dim=0)[:4],
        ]
    )
    return pooled


class ActorNet(nn.Module):
    def __init__(self, input_dim: int, action_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CriticNet(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


@dataclass
class TrainStats:
    episode: int
    steps: int
    generated: float
    delivered: float
    dropped: float
    pdr: float
    drop_ratio: float
    actor_loss: float
    critic_loss: float
    entropy: float


class MAPPOTrainer:
    def __init__(
        self,
        project_root: Path,
        device: str = "cpu",
        reward_weight_overrides: Optional[Dict[str, float]] = None,
        include_queue_feature: bool = True,
        rollout_steps_override: Optional[int] = None,
    ) -> None:
        self.project_root = project_root
        self.device = torch.device(device)
        self.reward_weight_overrides = reward_weight_overrides or {}
        self.include_queue_feature = include_queue_feature
        self.rollout_steps_override = rollout_steps_override
        self._load_config()

        self.env = RoutingEnv.from_project_root(
            project_root,
            seed=self.seed_list[0],
            reward_weight_overrides=self.reward_weight_overrides,
            include_queue_feature=self.include_queue_feature,
        )
        self.obs_dim, self.action_dim, self.global_dim = self._infer_dims()

        self.actor = ActorNet(self.obs_dim, self.action_dim).to(self.device)
        self.critic = CriticNet(self.global_dim).to(self.device)
        self.optimizer = optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=self.learning_rate,
        )
        self.buffer = RolloutBuffer()

    def _load_config(self) -> None:
        with (self.project_root / "config" / "train.yaml").open("r", encoding="utf-8") as fp:
            cfg = yaml.safe_load(fp)
        t = cfg["training"]
        self.episodes = int(t["episodes"])
        self.seed_list = [int(x) for x in t["random_seeds"]]
        self.gamma = float(t["gamma"])
        self.gae_lambda = float(t["gae_lambda"])
        self.learning_rate = float(t["learning_rate"])
        self.batch_size = int(t["batch_size"])
        self.rollout_steps = int(t["rollout_steps"])
        self.ppo_epochs = int(t["ppo_epochs"])
        self.clip_ratio = float(t["clip_ratio"])
        self.max_grad_norm = float(t["max_grad_norm"])
        self.entropy_coef = float(t["entropy_coef"])
        self.value_loss_coef = float(t["value_loss_coef"])
        if self.rollout_steps_override is not None and self.rollout_steps_override > 0:
            self.rollout_steps = int(self.rollout_steps_override)

    def _infer_dims(self) -> tuple[int, int, int]:
        obs = self.env.reset()
        first = next(iter(obs.values()))
        obs_dim = len(first["self"] + first["destination"] + first["neighbors"])
        action_dim = len(first["action_mask"])
        global_dim = len(_global_state_from_obs(obs))
        return obs_dim, action_dim, global_dim

    def _sample_actions(
        self,
        obs_dict: Dict[int, Dict[str, List[float]]],
    ) -> tuple[Dict[int, int], torch.Tensor]:
        global_state = _global_state_from_obs(obs_dict).to(self.device)
        actions: Dict[int, int] = {}
        for node_id, node_obs in obs_dict.items():
            obs_tensor = _flatten_obs(node_obs).to(self.device)
            mask_tensor = torch.tensor(node_obs["action_mask"], dtype=torch.float32, device=self.device)
            logits = self.actor(obs_tensor.unsqueeze(0)).squeeze(0)
            masked_logits = logits.masked_fill(mask_tensor <= 0, -1e9)
            dist = torch.distributions.Categorical(logits=masked_logits)
            action = dist.sample()
            actions[node_id] = int(action.item())
        return actions, global_state

    def collect_rollout(self) -> dict:
        obs = self.env.reset()
        self.buffer.clear()
        total_steps = 0
        last_info = {}

        while total_steps < self.rollout_steps:
            actions, global_state = self._sample_actions(obs)
            next_obs, rewards, done, info = self.env.step(actions)
            total_steps += 1
            last_info = info

            for node_id, node_obs in obs.items():
                obs_tensor = _flatten_obs(node_obs).to(self.device)
                mask_tensor = torch.tensor(node_obs["action_mask"], dtype=torch.float32, device=self.device)
                action = torch.tensor(actions[node_id], dtype=torch.long, device=self.device)

                with torch.no_grad():
                    logits = self.actor(obs_tensor.unsqueeze(0)).squeeze(0)
                    new_log_prob, _ = masked_categorical_log_prob_entropy(
                        logits.unsqueeze(0),
                        action.unsqueeze(0),
                        mask_tensor.unsqueeze(0),
                    )
                    value = self.critic(global_state.unsqueeze(0)).squeeze(0)

                self.buffer.add(
                    Transition(
                        obs=obs_tensor,
                        global_state=global_state,
                        action=action,
                        log_prob=new_log_prob.detach(),
                        value=value.detach(),
                        reward=torch.tensor(rewards.get(node_id, 0.0), dtype=torch.float32, device=self.device),
                        done=torch.tensor(float(done), dtype=torch.float32, device=self.device),
                        action_mask=mask_tensor,
                    )
                )

            obs = next_obs
            if done:
                obs = self.env.reset()

        self.buffer.compute_gae(self.gamma, self.gae_lambda)
        return {"steps": total_steps, "last_info": last_info}

    def update_policy(self) -> tuple[float, float, float]:
        batch = self.buffer.as_tensors()
        n = batch["obs"].shape[0]
        indices = list(range(n))
        actor_losses: List[float] = []
        critic_losses: List[float] = []
        entropies: List[float] = []

        for _ in range(self.ppo_epochs):
            random.shuffle(indices)
            for start in range(0, n, self.batch_size):
                idx = indices[start : start + self.batch_size]
                obs = batch["obs"][idx].to(self.device)
                global_state = batch["global_state"][idx].to(self.device)
                actions = batch["action"][idx].to(self.device)
                old_log_prob = batch["old_log_prob"][idx].to(self.device)
                advantages = batch["advantages"][idx].to(self.device)
                returns = batch["returns"][idx].to(self.device)
                action_mask = batch["action_mask"][idx].to(self.device)

                logits = self.actor(obs)
                new_log_prob, entropy = masked_categorical_log_prob_entropy(logits, actions, action_mask)
                values = self.critic(global_state)

                actor_loss = ppo_clipped_policy_loss(
                    new_log_prob=new_log_prob,
                    old_log_prob=old_log_prob,
                    advantages=advantages,
                    clip_ratio=self.clip_ratio,
                )
                critic_loss = value_function_loss(values=values, returns=returns)
                entropy_loss = -entropy.mean()
                total_loss = (
                    actor_loss
                    + self.value_loss_coef * critic_loss
                    + self.entropy_coef * entropy_loss
                )

                self.optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()),
                    self.max_grad_norm,
                )
                self.optimizer.step()

                actor_losses.append(float(actor_loss.item()))
                critic_losses.append(float(critic_loss.item()))
                entropies.append(float(entropy.mean().item()))

        return (
            sum(actor_losses) / max(len(actor_losses), 1),
            sum(critic_losses) / max(len(critic_losses), 1),
            sum(entropies) / max(len(entropies), 1),
        )

    def load_checkpoint(self, checkpoint_path: Path) -> int:
        payload = torch.load(checkpoint_path, map_location=self.device)
        self.actor.load_state_dict(payload["actor_state_dict"])
        self.critic.load_state_dict(payload["critic_state_dict"])
        if "optimizer_state_dict" in payload:
            self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        return int(payload.get("episode", 0))

    def train(
        self,
        override_episodes: int | None = None,
        start_episode: int = 1,
        metrics_csv_name: str = "train_metrics.csv",
        append_metrics: bool = False,
    ) -> List[TrainStats]:
        episodes = override_episodes or self.episodes
        stats: List[TrainStats] = []
        ckpt_dir = self.project_root / "artifacts" / "checkpoints"
        log_dir = self.project_root / "artifacts" / "logs"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        csv_path = log_dir / metrics_csv_name

        file_mode = "a" if append_metrics else "w"
        with csv_path.open(file_mode, encoding="utf-8", newline="") as fp:
            writer = csv.writer(fp)
            if not append_metrics:
                writer.writerow(
                    [
                        "episode",
                        "steps",
                        "generated",
                        "delivered",
                        "dropped",
                        "pdr",
                        "drop_ratio",
                        "actor_loss",
                        "critic_loss",
                        "entropy",
                    ]
                )

            for episode in range(start_episode, episodes + 1):
                rollout_meta = self.collect_rollout()
                actor_loss, critic_loss, entropy = self.update_policy()
                info = rollout_meta["last_info"]
                generated = float(info.get("generated_packets_total", 0.0))
                delivered = float(info.get("delivered_packets_total", 0.0))
                dropped = float(info.get("dropped_packets_total", 0.0))
                pdr = delivered / max(generated, 1.0)
                drop_ratio = dropped / max(generated, 1.0)

                row = TrainStats(
                    episode=episode,
                    steps=int(rollout_meta["steps"]),
                    generated=generated,
                    delivered=delivered,
                    dropped=dropped,
                    pdr=pdr,
                    drop_ratio=drop_ratio,
                    actor_loss=actor_loss,
                    critic_loss=critic_loss,
                    entropy=entropy,
                )
                stats.append(row)
                writer.writerow(
                    [
                        row.episode,
                        row.steps,
                        row.generated,
                        row.delivered,
                        row.dropped,
                        row.pdr,
                        row.drop_ratio,
                        row.actor_loss,
                        row.critic_loss,
                        row.entropy,
                    ]
                )

                if episode % 10 == 0 or episode == episodes:
                    torch.save(
                        {
                            "episode": episode,
                            "actor_state_dict": self.actor.state_dict(),
                            "critic_state_dict": self.critic.state_dict(),
                            "optimizer_state_dict": self.optimizer.state_dict(),
                        },
                        ckpt_dir / f"mappo_ep{episode}.pt",
                    )
        return stats

