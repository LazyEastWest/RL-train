from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Tuple

from .visibility import distance_km


@dataclass(frozen=True)
class LinkBudgetConfig:
    frequency_hz: float = 2.2e10
    bandwidth_hz: float = 2.0e7
    tx_power_dbm: float = 33.0
    tx_gain_dbi: float = 30.0
    rx_gain_dbi: float = 30.0
    noise_figure_db: float = 3.0
    system_loss_db: float = 2.0
    propagation_speed_km_s: float = 299792.458


def propagation_delay_ms(distance_km_value: float, propagation_speed_km_s: float) -> float:
    return (distance_km_value / propagation_speed_km_s) * 1000.0


def _snr_db(distance_km_value: float, cfg: LinkBudgetConfig) -> float:
    if distance_km_value <= 0:
        return 0.0

    distance_km_value = max(distance_km_value, 1e-6)
    freq_ghz = cfg.frequency_hz / 1e9

    # Friis in dB (distance in km, frequency in GHz).
    fspl_db = 92.45 + 20.0 * math.log10(distance_km_value) + 20.0 * math.log10(freq_ghz)
    received_power_dbm = (
        cfg.tx_power_dbm + cfg.tx_gain_dbi + cfg.rx_gain_dbi - fspl_db - cfg.system_loss_db
    )
    noise_floor_dbm = -174.0 + 10.0 * math.log10(cfg.bandwidth_hz) + cfg.noise_figure_db
    return received_power_dbm - noise_floor_dbm


def _capacity_mbps(snr_db: float, bandwidth_hz: float) -> float:
    snr_linear = max(10.0 ** (snr_db / 10.0), 1e-9)
    capacity_bps = bandwidth_hz * math.log2(1.0 + snr_linear)
    return capacity_bps / 1e6


def compute_link_attributes(
    pos_a: Tuple[float, float, float],
    pos_b: Tuple[float, float, float],
    cfg: LinkBudgetConfig,
) -> Dict[str, float]:
    d_km = distance_km(pos_a, pos_b)
    delay_ms = propagation_delay_ms(d_km, cfg.propagation_speed_km_s)
    snr_db = _snr_db(d_km, cfg)
    cap_mbps = _capacity_mbps(snr_db, cfg.bandwidth_hz)
    return {
        "distance_km": d_km,
        "propagation_delay_ms": delay_ms,
        "snr_db": snr_db,
        "capacity_mbps": cap_mbps,
    }

