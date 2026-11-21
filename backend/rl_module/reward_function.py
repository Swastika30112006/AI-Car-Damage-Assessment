"""
Multi-Objective Reward Function for Vehicle Repair Recommendation RL Agent.

Prioritizes:
1. Safety (Highest Priority) - Heavy negative penalties for hazardous under-repair.
2. Technical Suitability - Rewarding correct OEM repair standards.
3. Restored Finish & Structural Quality.
4. Economic Proportionality (Reasonable Cost Efficiency).
5. Turnaround Duration Efficiency.
"""

from typing import Any, Dict, Tuple
from backend.rl_module.action_space import (
    ACTION_METADATA,
    ACTION_PANEL_REPAIR,
    ACTION_PANEL_REPLACEMENT,
    ACTION_PDR,
    ACTION_PROFESSIONAL_INSPECTION,
    ACTION_SCRATCH_REMOVAL,
    is_action_eligible,
)
from backend.rl_module.state_space import (
    normalize_damage_type,
    normalize_part,
    normalize_severity,
    normalize_vehicle_category,
)


# Multi-objective weights
W_SAFETY = 1.5
W_SUITABILITY = 1.2
W_QUALITY = 0.8
W_COST = 0.4
W_TIME = 0.3


def compute_reward(
    damage_type: str,
    severity: str,
    part: str,
    vehicle_category: str,
    action_id: int,
    simulated_cost: float,
    simulated_duration: float,
    outcome_quality: float,
) -> Tuple[float, Dict[str, Any]]:
    """
    Computes scalar reward for state-action pair with explanatory breakdown.
    Returns (total_reward, breakdown_dict).
    """
    dtype = normalize_damage_type(damage_type)
    sev = normalize_severity(severity)
    p = normalize_part(part)
    vcat = normalize_vehicle_category(vehicle_category)

    # 1. Eligibility & Safety Constraint Check
    is_eligible, reason = is_action_eligible(dtype, sev, p, vcat, action_id)

    if not is_eligible:
        # Determine penalty severity
        is_structural = p == "structural"
        is_severe = sev == "severe"

        if (is_structural or is_severe) and action_id in [ACTION_PDR, ACTION_SCRATCH_REMOVAL]:
            # Extremely hazardous under-repair (e.g. attempting cosmetic buffing on a collapsed chassis)
            penalty = -65.0
            safety_flag = "CRITICAL_SAFETY_VIOLATION"
        elif sev == "minor" and action_id == ACTION_PANEL_REPLACEMENT:
            # Extreme waste / insurance inflation
            penalty = -35.0
            safety_flag = "EXCESSIVE_OVER_REPAIR"
        else:
            penalty = -45.0
            safety_flag = "INELIGIBLE_PROCEDURE"

        breakdown = {
            "total_reward": round(penalty, 2),
            "is_eligible": False,
            "safety_flag": safety_flag,
            "reason": reason,
            "components": {
                "safety_score": penalty,
                "suitability_score": 0.0,
                "quality_score": 0.0,
                "cost_score": 0.0,
                "time_score": 0.0,
            },
        }
        return penalty, breakdown

    # 2. Technical Suitability Score S in [1.0, 10.0]
    suitability_score = 5.0
    if dtype == "dent":
        if sev == "minor" and p in ["door", "hood", "fender", "panel"]:
            if action_id == ACTION_PDR:
                suitability_score = 10.0  # Best: Non-invasive, preserves OEM factory paint
            elif action_id == ACTION_PANEL_REPAIR:
                suitability_score = 6.0   # Acceptable but unnecessary paint stripping
        elif sev == "moderate":
            if action_id == ACTION_PANEL_REPAIR:
                suitability_score = 9.5   # Best: Standard body reshaping
            elif action_id == ACTION_PANEL_REPLACEMENT:
                suitability_score = 7.0   # Valid if labor is high
        elif sev == "severe":
            if action_id == ACTION_PROFESSIONAL_INSPECTION:
                suitability_score = 10.0  # Safety first
            elif action_id == ACTION_PANEL_REPLACEMENT:
                suitability_score = 9.0   # Replacement required

    elif dtype == "scratch":
        if sev in ["minor", "moderate"]:
            if action_id == ACTION_SCRATCH_REMOVAL:
                suitability_score = 10.0  # Direct target action
            elif action_id == ACTION_PANEL_REPAIR:
                suitability_score = 6.5   # Full respray
        elif sev == "severe":
            if action_id == ACTION_PROFESSIONAL_INSPECTION:
                suitability_score = 9.0
            elif action_id == ACTION_PANEL_REPLACEMENT:
                suitability_score = 8.5

    elif dtype in ["crack", "glass_breakage"]:
        if action_id == ACTION_PANEL_REPLACEMENT:
            suitability_score = 10.0      # Cracked panels/glass must be replaced
        elif action_id == ACTION_PROFESSIONAL_INSPECTION:
            suitability_score = 9.0

    elif dtype == "other":
        if action_id == ACTION_PROFESSIONAL_INSPECTION:
            suitability_score = 9.5
        elif action_id == ACTION_PANEL_REPAIR:
            suitability_score = 7.0

    # 3. Safety Assurance Score in [5.0, 10.0]
    safety_score = 8.0
    if sev == "severe" or p == "structural":
        if action_id == ACTION_PROFESSIONAL_INSPECTION:
            safety_score = 10.0
        elif action_id == ACTION_PANEL_REPLACEMENT:
            safety_score = 9.0
    elif action_id == ACTION_PDR and sev == "minor":
        safety_score = 9.5  # Zero structural alteration

    # 4. Restored Quality Score in [0.0, 10.0]
    quality_score = float(outcome_quality * 10.0)

    # 5. Cost Efficiency Score in [-5.0, +5.0]
    # Reward cost proportional to damage, avoid rewarding dangerous penny-pinching
    if simulated_cost < 3000:
        cost_score = 4.0
    elif simulated_cost < 8000:
        cost_score = 3.0
    elif simulated_cost < 18000:
        cost_score = 1.5
    else:
        cost_score = 0.5

    # 6. Time Efficiency Score in [0.0, 5.0]
    if simulated_duration <= 4.5:
        time_score = 4.5
    elif simulated_duration <= 16.0:
        time_score = 3.0
    elif simulated_duration <= 32.0:
        time_score = 1.5
    else:
        time_score = 0.5

    # Total Weighted Reward
    total_reward = (
        W_SAFETY * safety_score
        + W_SUITABILITY * suitability_score
        + W_QUALITY * quality_score
        + W_COST * cost_score
        + W_TIME * time_score
    )

    breakdown = {
        "total_reward": round(total_reward, 2),
        "is_eligible": True,
        "safety_flag": "PASSED_STANDARDS",
        "reason": reason,
        "components": {
            "safety_score": round(safety_score * W_SAFETY, 2),
            "suitability_score": round(suitability_score * W_SUITABILITY, 2),
            "quality_score": round(quality_score * W_QUALITY, 2),
            "cost_score": round(cost_score * W_COST, 2),
            "time_score": round(time_score * W_TIME, 2),
        },
    }

    return round(total_reward, 2), breakdown
