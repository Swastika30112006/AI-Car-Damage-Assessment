"""
Haversine Formula Implementation for Geographical Distance Calculation.
Provides spherical distance computation between coordinates (WGS-84) on Earth.

Mathematical Formulation:
    a = sin²(Δφ/2) + cos(φ1) * cos(φ2) * sin²(Δλ/2)
    c = 2 * atan2(√a, √(1-a))
    d = R * c

Where:
    φ1, φ2 = latitudes of points 1 and 2 in radians
    Δφ     = latitude difference (φ2 - φ1) in radians
    Δλ     = longitude difference (λ2 - λ1) in radians
    R      = Earth's volumetric mean radius (6371.0088 km)
    d      = great-circle distance in kilometres
"""

import math
from typing import Tuple

# Earth's volumetric mean radius in kilometres as defined by IUGG
EARTH_RADIUS_KM: float = 6371.0


def validate_coordinates(lat: float, lon: float, point_name: str = "Coordinate") -> None:
    """
    Validates geographical coordinates within physical Earth bounds.
    Latitude must be in [-90.0, 90.0], Longitude must be in [-180.0, 180.0].
    """
    if not isinstance(lat, (int, float)) or not isinstance(lon, (int, float)):
        raise TypeError(f"{point_name} latitude and longitude must be numeric values. Got lat={type(lat)}, lon={type(lon)}")

    if math.isnan(lat) or math.isnan(lon) or math.isinf(lat) or math.isinf(lon):
        raise ValueError(f"{point_name} contains NaN or infinite coordinates: lat={lat}, lon={lon}")

    if not (-90.0 <= lat <= 90.0):
        raise ValueError(f"{point_name} latitude {lat} is out of valid range [-90.0, 90.0] degrees.")

    if not (-180.0 <= lon <= 180.0):
        raise ValueError(f"{point_name} longitude {lon} is out of valid range [-180.0, 180.0] degrees.")


def haversine_distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calculates the exact great-circle distance in kilometres between two coordinates
    using the Haversine formula.

    Args:
        lat1: Latitude of point 1 in decimal degrees.
        lon1: Longitude of point 1 in decimal degrees.
        lat2: Latitude of point 2 in decimal degrees.
        lon2: Longitude of point 2 in decimal degrees.

    Returns:
        Great-circle distance in kilometres (float >= 0.0).
    """
    validate_coordinates(lat1, lon1, "Point 1 (Origin)")
    validate_coordinates(lat2, lon2, "Point 2 (Destination)")

    # Identical points check
    if lat1 == lat2 and lon1 == lon2:
        return 0.0

    # Convert degrees to radians
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    # Haversine formula
    sin_half_dphi = math.sin(delta_phi / 2.0)
    sin_half_dlambda = math.sin(delta_lambda / 2.0)

    a = (sin_half_dphi ** 2) + math.cos(phi1) * math.cos(phi2) * (sin_half_dlambda ** 2)

    # Clamp `a` to [0.0, 1.0] to guard against floating-point inaccuracies
    a = min(1.0, max(0.0, a))

    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    distance = EARTH_RADIUS_KM * c

    return round(distance, 4)
