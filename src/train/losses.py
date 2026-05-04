from __future__ import annotations

import torch


def masked_categorical_log_prob_entropy(
    logits: torch.Tensor,
    actions: torch.Tensor,
    action_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    masked_logits = logits.masked_fill(action_mask <= 0, -1e9)
    dist = torch.distributions.Categorical(logits=masked_logits)
    log_prob = dist.log_prob(actions)
    entropy = dist.entropy()
    return log_prob, entropy


def ppo_clipped_policy_loss(
    new_log_prob: torch.Tensor,
    old_log_prob: torch.Tensor,
    advantages: torch.Tensor,
    clip_ratio: float,
) -> torch.Tensor:
    ratio = torch.exp(new_log_prob - old_log_prob)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * advantages
    return -torch.min(unclipped, clipped).mean()


def value_function_loss(
    values: torch.Tensor,
    returns: torch.Tensor,
) -> torch.Tensor:
    return ((values - returns) ** 2).mean()

