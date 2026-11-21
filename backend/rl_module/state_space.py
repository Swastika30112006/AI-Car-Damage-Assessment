"""
State Space Representation and Discrete State Encoder for Tabular Q-Learning.

Discretizes multi-modal vehicle damage signals into a structured state space:
- 5 Damage Types
- 3 Damage Severities
- 6 Vehicle Part Categories
- 3 Vehicle Segment Classes
Total Discrete States = 5 x 3 x 6 x 3 = 270 states.
"""

from typing import List, Tuple


DAMAGE_TYPES: List[str] = ["dent", "scratch", "crack", "glass_breakage", "other"]
SEVERITY_LEVELS: List[str] = ["minor", "moderate", "severe"]
PART_CATEGORIES: List[str] = ["bumper", "door", "hood", "fender", "panel", "structural"]
VEHICLE_CATEGORIES: List[str] = ["hatchback", "sedan", "suv"]

TOTAL_STATES: int = (
    len(DAMAGE_TYPES) * len(SEVERITY_LEVELS) * len(PART_CATEGORIES) * len(VEHICLE_CATEGORIES)
)


def normalize_damage_type(raw_type: str) -> str:
    """Normalizes YOLO damage class name into canonical categories."""
    if not raw_type:
        return "other"
    t = str(raw_type).lower().strip()
    if "dent" in t:
        return "dent"
    elif "scratch" in t or "scuff" in t or "paint" in t:
        return "scratch"
    elif "crack" in t or "tear" in t or "puncture" in t:
        return "crack"
    elif "glass" in t or "windshield" in t or "shatter" in t or "lamp" in t:
        return "glass_breakage"
    return "other"


def normalize_severity(raw_sev: str) -> str:
    """Normalizes ANN or rule-based severity into 'minor', 'moderate', or 'severe'."""
    if not raw_sev:
        return "moderate"
    s = str(raw_sev).lower().strip()
    if "min" in s or "low" in s:
        return "minor"
    elif "sev" in s or "high" in s or "critical" in s:
        return "severe"
    return "moderate"


def normalize_part(raw_part: str) -> str:
    """Normalizes vehicle component or category into standard part class."""
    if not raw_part:
        return "panel"
    p = str(raw_part).lower().strip()
    if "bumper" in p:
        return "bumper"
    elif "door" in p:
        return "door"
    elif "hood" in p or "bonnet" in p:
        return "hood"
    elif "fender" in p or "quarter" in p:
        return "fender"
    elif "pillar" in p or "chassis" in p or "frame" in p or "structural" in p or "crumple" in p:
        return "structural"
    return "panel"


def normalize_vehicle_category(raw_cat: str) -> str:
    """Normalizes vehicle category into 'hatchback', 'sedan', or 'suv'."""
    if not raw_cat:
        return "suv"
    c = str(raw_cat).lower().strip()
    if "hatch" in c:
        return "hatchback"
    elif "sedan" in c or "saloon" in c or "notchback" in c:
        return "sedan"
    return "suv"  # default covers compact suv, midsize suv, full-size, mpv


def encode_state(
    damage_type: str,
    severity: str,
    part: str,
    vehicle_category: str,
) -> int:
    """
    Maps 4-tuple of categorical features into a unique discrete integer state index [0, 269].
    """
    d_norm = normalize_damage_type(damage_type)
    s_norm = normalize_severity(severity)
    p_norm = normalize_part(part)
    v_norm = normalize_vehicle_category(vehicle_category)

    d_idx = DAMAGE_TYPES.index(d_norm)
    s_idx = SEVERITY_LEVELS.index(s_norm)
    p_idx = PART_CATEGORIES.index(p_norm)
    v_idx = VEHICLE_CATEGORIES.index(v_norm)

    # Flattened row-major index
    # idx = d_idx * (3 * 6 * 3) + s_idx * (6 * 3) + p_idx * 3 + v_idx
    idx = (
        d_idx * (len(SEVERITY_LEVELS) * len(PART_CATEGORIES) * len(VEHICLE_CATEGORIES))
        + s_idx * (len(PART_CATEGORIES) * len(VEHICLE_CATEGORIES))
        + p_idx * len(VEHICLE_CATEGORIES)
        + v_idx
    )
    return idx


def decode_state(state_idx: int) -> Tuple[str, str, str, str]:
    """Decodes discrete integer state index back to (damage_type, severity, part, vehicle_category)."""
    assert 0 <= state_idx < TOTAL_STATES, f"State index {state_idx} out of range [0, {TOTAL_STATES-1}]"

    rem = state_idx
    v_len = len(VEHICLE_CATEGORIES)
    p_len = len(PART_CATEGORIES)
    s_len = len(SEVERITY_LEVELS)

    v_idx = rem % v_len
    rem //= v_len

    p_idx = rem % p_len
    rem //= p_len

    s_idx = rem % s_len
    rem //= s_len

    d_idx = rem

    return (
        DAMAGE_TYPES[d_idx],
        SEVERITY_LEVELS[s_idx],
        PART_CATEGORIES[p_idx],
        VEHICLE_CATEGORIES[v_idx],
    )


def get_state_key(
    damage_type: str,
    severity: str,
    part: str,
    vehicle_category: str,
) -> str:
    """Returns human-readable canonical state identifier string."""
    d = normalize_damage_type(damage_type)
    s = normalize_severity(severity)
    p = normalize_part(part)
    v = normalize_vehicle_category(vehicle_category)
    return f"{d}_{s}_{p}_{v}"
