"""
Intelligent Multi-Criteria Garage Ranking and Recommendation Algorithm.
Applies weighted multi-objective scoring and normalized sorting to rank vehicle repair centres.

Mathematical Formulation:
    Garage Score = (W_dist * S_dist) + (W_rating * S_rating) + (W_spec * S_spec) + (W_avail * S_avail) + (W_brand * S_brand)

Where:
    - S_dist: Normalized proximity score in [0.0, 1.0] using min-max inverse scaling.
    - S_rating: Normalized quality score (rating / 5.0).
    - S_spec: Jaccard/keyword alignment between required repair capabilities and workshop services.
    - S_avail: Operating status score (active business hours, open today).
    - S_brand: OEM authorization bonus when vehicle brand matches workshop dealership.

Complexity:
    - Normalization & Feature Scoring: O(N * S) where N = garages, S = services per garage.
    - Ranking Sort (Python Timsort): O(N log N) worst & average time, O(N) space.
"""

from typing import Any, Dict, List, Optional, Set, Tuple


# Damage type to repair specialization semantic dictionary
DAMAGE_SPECIALIZATION_MAP: Dict[str, List[str]] = {
    "dent": [
        "denting & painting",
        "dent pulling",
        "panel beating",
        "express body repair",
        "paintless dent repair",
        "pdr",
        "fast body repair",
    ],
    "scratch": [
        "scratch removal",
        "denting & painting",
        "german paint booth",
        "bake paint booth",
        "oem paint booth",
        "multi-coat painting",
        "robotic painting",
        "anti-corrosion painting",
    ],
    "crack": [
        "major bodywork",
        "accident collision repair",
        "panel replacement",
        "collision specialists",
    ],
    "glass_shatter": [
        "glass replacement",
        "windshield repair",
        "accident collision repair",
        "ultrasonic body inspection",
    ],
    "tear_or_hole": [
        "major bodywork",
        "accident collision repair",
        "panel replacement",
        "chassis straightening",
    ],
    "severe": [
        "laser chassis alignment",
        "chassis straightening",
        "ultrasonic body inspection",
        "accident collision repair",
        "major bodywork",
        "advanced adas & bodyshop",
    ],
}

DEFAULT_WEIGHTS: Dict[str, float] = {
    "distance": 0.30,
    "specialization": 0.30,
    "rating": 0.20,
    "availability": 0.10,
    "brand_match": 0.10,
}


def infer_required_specializations(
    damage_types: Optional[List[str]] = None,
    overall_severity: Optional[str] = None,
    rl_recommended_action: Optional[str] = None,
) -> Tuple[List[str], str]:
    """
    Derives key required workshop capabilities from YOLO damage detections,
    ANN/YOLO severity, and RL recommended repair action.
    """
    required_keywords: Set[str] = set()
    dt_list = [d.lower().strip() for d in (damage_types or []) if d]

    # Map each detected damage category
    for dt in dt_list:
        for key, keywords in DAMAGE_SPECIALIZATION_MAP.items():
            if key in dt:
                required_keywords.update(keywords)

    # Incorporate severity
    sev = (overall_severity or "").lower()
    if "severe" in sev or "heavy" in sev:
        required_keywords.update(DAMAGE_SPECIALIZATION_MAP["severe"])

    # Incorporate RL repair action if available
    if rl_recommended_action:
        act = rl_recommended_action.lower()
        if "pdr" in act or "paintless" in act:
            required_keywords.update(["paintless dent repair", "dent pulling", "express body repair"])
        elif "scratch" in act or "repaint" in act:
            required_keywords.update(["scratch removal", "bake paint booth", "multi-coat painting"])
        elif "inspection" in act:
            required_keywords.update(["laser chassis alignment", "ultrasonic body inspection", "diagnostic scan"])
        elif "replacement" in act:
            required_keywords.update(["panel replacement", "oem paint booth", "major bodywork"])

    # Fallback default if no damages detected
    if not required_keywords:
        required_keywords.update(["denting & painting", "collision repair", "general maintenance"])

    primary_need = "General Collision Repair"
    if any(k in dt_list for k in ["dent"]):
        primary_need = "Precision Denting & Body Repair"
    elif any(k in dt_list for k in ["scratch"]):
        primary_need = "Automotive Refinishing & Paint Booth"
    elif "severe" in sev:
        primary_need = "Structural Alignment & Authorized Crash Repair"

    return sorted(list(required_keywords)), primary_need


def calculate_specialization_score(
    garage_services: List[str],
    required_keywords: List[str],
) -> Tuple[float, List[str]]:
    """
    Computes specialization score in [0.0, 1.0] by matching garage services against required capabilities.
    Also returns list of matched capabilities for explainability.
    """
    if not required_keywords:
        return 0.5, []

    matched = set()
    norm_services = [s.lower() for s in garage_services]

    for req in required_keywords:
        for s in norm_services:
            if req in s or s in req or any(token in s for token in req.split() if len(token) > 4):
                matched.add(s)

    # Ratio of matched services to a benchmark saturation threshold (e.g. 2-3 matching capabilities)
    match_count = len(matched)
    score = min(1.0, match_count / 2.5) if match_count > 0 else 0.15
    return round(score, 3), sorted(list(matched))


def rank_garages(
    garages: List[Dict[str, Any]],
    user_lat: float,
    user_lon: float,
    damage_types: Optional[List[str]] = None,
    overall_severity: Optional[str] = None,
    vehicle_make: Optional[str] = None,
    rl_recommended_action: Optional[str] = None,
    custom_weights: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    """
    Ranks repair centres using normalized multi-criteria utility scoring.

    Args:
        garages: List of candidate repair centres (from verified database or OSM).
        user_lat: User latitude.
        user_lon: User longitude.
        damage_types: List of detected damage classes (e.g. ['dent', 'scratch']).
        overall_severity: 'minor', 'moderate', or 'severe'.
        vehicle_make: Vehicle brand string (e.g. 'Tata Motors', 'Toyota').
        rl_recommended_action: Strategy from RL agent.
        custom_weights: Optional user/surveyor weight overrides.

    Returns:
        Sorted list of garages with composite ranking scores, rank index, and explainability breakdown.
    """
    if not garages:
        return []

    weights = dict(DEFAULT_WEIGHTS)
    if custom_weights:
        weights.update(custom_weights)

    # Normalize weights to sum to 1.0
    total_w = sum(weights.values())
    if total_w > 0:
        weights = {k: v / total_w for k, v in weights.items()}

    # 1. Infer required technical specializations
    req_keywords, primary_need = infer_required_specializations(
        damage_types=damage_types,
        overall_severity=overall_severity,
        rl_recommended_action=rl_recommended_action,
    )

    # 2. Extract distance bounds for normalization
    distances = [float(g.get("distanceKm", 10.0)) for g in garages]
    min_dist = min(distances) if distances else 0.0
    max_dist = max(distances) if distances else 30.0
    dist_norm_bound = max(30.0, max_dist)

    make_clean = (vehicle_make or "").lower().strip()

    scored_garages: List[Dict[str, Any]] = []

    for g in garages:
        item = dict(g)
        dist = float(item.get("distanceKm", 10.0))

        # --- A. Distance Score (Linear Proximity Decay in [0.0, 1.0]) ---
        s_dist = max(0.0, min(1.0, 1.0 - (dist / dist_norm_bound)))

        # --- B. Rating Score (Do not invent ratings) ---
        rating_val = item.get("rating")
        has_real_rating = rating_val is not None and isinstance(rating_val, (int, float)) and rating_val > 0
        if has_real_rating:
            s_rating = max(0.0, min(1.0, rating_val / 5.0))
            item["hasRealRating"] = True
            item["ratingDisplay"] = f"{rating_val:.1f}"
        else:
            # Unrated garages receive a neutral unrated score, explicitly marked
            s_rating = 0.50
            item["rating"] = None
            item["hasRealRating"] = False
            item["isRatingEstimated"] = True
            item["ratingDisplay"] = "Unrated"

        # --- C. Specialization Score (Do not invent services) ---
        services = item.get("services") or []
        has_services = bool(services)
        item["hasSpecializationData"] = has_services
        if has_services:
            s_spec, matched_services = calculate_specialization_score(services, req_keywords)
        else:
            s_spec = 0.20
            matched_services = []

        # --- D. Availability Score ---
        hours_str = str(item.get("opening_hours") or "").lower()
        has_real_hours = bool(hours_str and hours_str not in ["not available", "none", ""])
        item["hasHoursData"] = has_real_hours
        item["isAvailabilityEstimated"] = not has_real_hours
        if "24/7" in hours_str:
            s_avail = 1.0
        elif "mon-sun" in hours_str:
            s_avail = 0.90
        elif "mon-sat" in hours_str:
            s_avail = 0.80
        elif has_real_hours:
            s_avail = 0.70
        else:
            s_avail = 0.50
            item["opening_hours"] = "Hours unavailable"

        # --- E. Brand Authorization Match Score ---
        brand_name = str(item.get("brand", "")).lower()
        g_name = str(item.get("name", "")).lower()
        is_auth = bool(item.get("is_authorised", False))

        is_brand_match = False
        if make_clean:
            is_brand_match = make_clean in brand_name or make_clean in g_name

        if is_brand_match and is_auth:
            s_brand = 1.0
        elif is_auth:
            s_brand = 0.75
        elif is_brand_match:
            s_brand = 0.85
        else:
            s_brand = 0.40

        # --- F. Composite Weighted Score (0 to 100) ---
        composite_score = (
            (weights["distance"] * s_dist)
            + (weights["specialization"] * s_spec)
            + (weights["rating"] * s_rating)
            + (weights["availability"] * s_avail)
            + (weights["brand_match"] * s_brand)
        ) * 100.0

        # Rationalized recommendation tag (professional, no emojis)
        reasons = []
        if is_brand_match:
            reasons.append(f"Official {vehicle_make} Centre")
        if matched_services:
            reasons.append(f"Specialized: {matched_services[0]}")
        if dist <= min_dist + 2.0:
            reasons.append("Closest Proximity")
        if has_real_rating and rating_val >= 4.4:
            reasons.append(f"Rated {rating_val:.1f}/5.0")

        item["rankingScore"] = round(composite_score, 1)
        item["scoreBreakdown"] = {
            "distanceScore": round(s_dist * 100, 1),
            "specializationScore": round(s_spec * 100, 1),
            "ratingScore": round(s_rating * 100, 1),
            "availabilityScore": round(s_avail * 100, 1),
            "brandScore": round(s_brand * 100, 1),
        }
        item["matchedSpecializations"] = matched_services
        item["primaryRequiredSpecialization"] = primary_need
        item["recommendationReason"] = " • ".join(reasons) if reasons else "Multi-brand Collision Repair"

        scored_garages.append(item)

    # Sort descending by rankingScore using Python's Timsort (O(N log N))
    scored_garages.sort(key=lambda x: x["rankingScore"], reverse=True)

    # Assign rank order and top recommendation badge
    for idx, g in enumerate(scored_garages):
        g["rank"] = idx + 1
        g["isTopRecommended"] = (idx == 0)
        g["isRecommended"] = (idx == 0)

    return scored_garages
