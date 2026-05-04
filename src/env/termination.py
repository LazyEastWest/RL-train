from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TerminationState:
    no_progress_steps: int = 0


def should_terminate(
    all_delivered: bool,
    current_time_s: int,
    sim_horizon_s: int,
    forwarded_packets: int,
    state: TerminationState,
    no_progress_limit: int = 30,
) -> bool:
    if all_delivered:
        return True
    if current_time_s >= sim_horizon_s:
        return True

    if forwarded_packets <= 0:
        state.no_progress_steps += 1
    else:
        state.no_progress_steps = 0

    return state.no_progress_steps >= no_progress_limit

