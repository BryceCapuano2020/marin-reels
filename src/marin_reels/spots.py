"""Hand-kept list of named Marin spots.

Coordinates are approximate, from public maps, and only need to be good to a few
hundred metres: each spot has a radius that decides when a ride "passes" it. Check and
tune them against real rides (add spots freely).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

EARTH_RADIUS_M = 6_371_000.0


@dataclass(frozen=True)
class Spot:
    name: str
    lat: float
    lon: float
    radius_m: float


# APPROXIMATE coordinates (public landmarks); radii are generous on purpose.
SPOTS: tuple[Spot, ...] = (
    Spot("Hawk Hill", 37.8275, -122.4990, 200.0),  # Conzelman Rd summit
    Spot("Alpine Dam", 37.9337, -122.6094, 200.0),
    Spot("Mt Tamalpais East Peak", 37.9236, -122.5963, 250.0),  # Ridgecrest Blvd end
    Spot("Bolinas-Fairfax Rd Summit", 37.9345, -122.6210, 250.0),
    Spot("Seven Sisters", 37.9222, -122.6125, 400.0),  # Ridgecrest Blvd
    Spot("Camino Alto Summit", 37.9050, -122.5470, 200.0),
    Spot("Paradise Loop", 37.9100, -122.4880, 800.0),
    Spot("White's Hill", 37.9797, -122.6026, 250.0),
)


def distance_to_spot_m(
    lat: npt.NDArray[np.float64], lon: npt.NDArray[np.float64], spot: Spot
) -> npt.NDArray[np.float64]:
    """Haversine distance in metres from each (lat, lon) to ``spot`` (NaN where unknown)."""
    p1 = np.radians(lat)
    p2 = np.radians(spot.lat)
    dphi = p2 - p1
    dlmb = np.radians(spot.lon) - np.radians(lon)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return np.asarray(2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a)), dtype=np.float64)
