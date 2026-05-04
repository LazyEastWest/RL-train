from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Tuple


Vector3 = Tuple[float, float, float]


@dataclass(frozen=True)
class OrbitConfig:
    total_satellites: int
    orbital_planes: int
    sats_per_plane: int
    phase_factor_f: int
    altitude_km: float
    inclination_deg: float
    earth_radius_km: float = 6371.0
    mu_km3_s2: float = 398600.4418


@dataclass(frozen=True)
class SatelliteState:
    sat_id: int
    plane_id: int
    slot_id: int
    time_s: int
    position_km: Vector3
    velocity_km_s: Vector3


def _sat_id(plane_id: int, slot_id: int, sats_per_plane: int) -> int:
    return plane_id * sats_per_plane + slot_id


def _mean_motion_rad_s(mu_km3_s2: float, orbit_radius_km: float) -> float:
    return math.sqrt(mu_km3_s2 / (orbit_radius_km**3))


def _raan_rad(plane_id: int, orbital_planes: int) -> float:
    return 2.0 * math.pi * plane_id / orbital_planes


def _walker_phase_rad(
    plane_id: int,
    slot_id: int,
    sats_per_plane: int,
    total_satellites: int,
    phase_factor_f: int,
) -> float:
    # Walker-delta phase convention:
    # phase = 2*pi*(slot/sats_per_plane + plane*F/total_satellites)
    return 2.0 * math.pi * (
        slot_id / sats_per_plane + (plane_id * phase_factor_f) / total_satellites
    )


def _state_from_elements(
    orbit_radius_km: float,
    inclination_rad: float,
    raan_rad: float,
    true_anomaly_rad: float,
    mean_motion_rad_s: float,
) -> Tuple[Vector3, Vector3]:
    cos_o = math.cos(raan_rad)
    sin_o = math.sin(raan_rad)
    cos_i = math.cos(inclination_rad)
    sin_i = math.sin(inclination_rad)
    cos_u = math.cos(true_anomaly_rad)
    sin_u = math.sin(true_anomaly_rad)

    x = orbit_radius_km * (cos_o * cos_u - sin_o * sin_u * cos_i)
    y = orbit_radius_km * (sin_o * cos_u + cos_o * sin_u * cos_i)
    z = orbit_radius_km * (sin_u * sin_i)

    vx = -orbit_radius_km * mean_motion_rad_s * (cos_o * sin_u + sin_o * cos_u * cos_i)
    vy = orbit_radius_km * mean_motion_rad_s * (-sin_o * sin_u + cos_o * cos_u * cos_i)
    vz = orbit_radius_km * mean_motion_rad_s * (cos_u * sin_i)

    return (x, y, z), (vx, vy, vz)


def generate_constellation_states(config: OrbitConfig, time_s: int) -> List[SatelliteState]:
    if config.total_satellites != config.orbital_planes * config.sats_per_plane:
        raise ValueError("total_satellites must equal orbital_planes * sats_per_plane")

    orbit_radius_km = config.earth_radius_km + config.altitude_km
    inclination_rad = math.radians(config.inclination_deg)
    n = _mean_motion_rad_s(config.mu_km3_s2, orbit_radius_km)

    states: List[SatelliteState] = []
    for plane_id in range(config.orbital_planes):
        raan = _raan_rad(plane_id, config.orbital_planes)
        for slot_id in range(config.sats_per_plane):
            phase0 = _walker_phase_rad(
                plane_id=plane_id,
                slot_id=slot_id,
                sats_per_plane=config.sats_per_plane,
                total_satellites=config.total_satellites,
                phase_factor_f=config.phase_factor_f,
            )
            u = phase0 + n * time_s
            pos, vel = _state_from_elements(
                orbit_radius_km=orbit_radius_km,
                inclination_rad=inclination_rad,
                raan_rad=raan,
                true_anomaly_rad=u,
                mean_motion_rad_s=n,
            )
            states.append(
                SatelliteState(
                    sat_id=_sat_id(plane_id, slot_id, config.sats_per_plane),
                    plane_id=plane_id,
                    slot_id=slot_id,
                    time_s=time_s,
                    position_km=pos,
                    velocity_km_s=vel,
                )
            )

    return states

