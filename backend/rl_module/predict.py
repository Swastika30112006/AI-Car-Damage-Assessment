"""
Inference Bridge for Reinforcement Learning Repair Recommendation Module.

Connects the trained Q-Learning policy with the live damage assessment pipeline:
YOLO Detections + Vehicle Identification + ANN Severity/Cost Engine -> RL Agent.
"""

from typing import Any, Dict, List, Optional
from backend.rl_module.agent import RepairRecommendationAgent

_GLOBAL_RL_AGENT: Optional[RepairRecommendationAgent] = None


def get_rl_agent() -> RepairRecommendationAgent:
    """Returns singleton instance of the trained RepairRecommendationAgent."""
    global _GLOBAL_RL_AGENT
    if _GLOBAL_RL_AGENT is None:
        _GLOBAL_RL_AGENT = RepairRecommendationAgent()
    return _GLOBAL_RL_AGENT


def predict_detection_repair_strategy(
    detection: Dict[str, Any],
    vehicle_info: Any = None,
    severity_override: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Evaluates a single detected damage instance and returns RL-recommended repair strategy.
    Consumes features from YOLO (class, confidence), Component Mapper (component),
    and ANN (annPrediction.predictedSeverity).
    """
    agent = get_rl_agent()

    # 1. Extract Damage Type
    damage_type = (
        detection.get("class")
        or detection.get("class_name")
        or detection.get("damage_type")
        or "dent"
    )

    # 2. Extract Severity (Prioritize ANN neural prediction, then direct field)
    ann_pred = detection.get("annPrediction") or {}
    severity = (
        severity_override
        or ann_pred.get("predictedSeverity")
        or detection.get("severity")
        or "Moderate"
    )

    # 3. Extract Damaged Part safely
    comp_obj = detection.get("component")
    if isinstance(comp_obj, dict):
        part = comp_obj.get("component_id") or comp_obj.get("name") or comp_obj.get("category") or "panel"
    elif isinstance(comp_obj, str):
        part = comp_obj
    else:
        part = (
            detection.get("component_name")
            or detection.get("component_id")
            or detection.get("componentCategory")
            or "panel"
        )
    if not isinstance(part, str):
        part = str(part)

    # 4. Extract Vehicle Category & Pricing Tiers
    v_cat = "suv"
    seg_mult = 1.35
    part_base_price = 6500.0

    if vehicle_info:
        v_cat = getattr(vehicle_info, "category", "suv")
        seg_mult = getattr(vehicle_info, "segment_cost_tier", 1.35)
        part_prices = getattr(vehicle_info, "part_prices", {})
        if isinstance(part_prices, dict) and part in part_prices:
            part_base_price = float(part_prices[part])
        elif isinstance(part_prices, dict) and len(part_prices) > 0:
            part_base_price = float(next(iter(part_prices.values())))

    # 5. Query RL Agent
    recommendation = agent.recommend_repair(
        damage_type=damage_type,
        severity=severity,
        part=part,
        vehicle_category=v_cat,
        part_baseline_price=part_base_price,
        segment_multiplier=seg_mult,
    )

    if recommendation.get("recommendation"):
        recommendation["strategyName"] = recommendation["recommendation"].get("strategyName")
        recommendation["shortReason"] = recommendation["recommendation"].get("shortReason")
        recommendation["reason"] = recommendation["recommendation"].get("shortReason")

    return recommendation


def predict_overall_repair_strategy(
    detections: List[Dict[str, Any]],
    vehicle_info: Any = None,
    ann_overall: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Aggregates per-detection RL recommendations into an overall vehicle repair strategy.
    Identifies primary action, total estimated duration, safety escalations, and cost sum.
    """
    agent = get_rl_agent()
    if not detections:
        return {
            "status": "NO_DAMAGE_DETECTED",
            "primaryStrategy": "No Repair Required",
            "totalEstimatedCost": 0,
            "totalEstimatedDurationHours": 0.0,
            "safetyEscalationRequired": False,
            "detectionsCount": 0,
            "perDetectionRecommendations": [],
            "simulationDisclaimer": "RL policy trained in simulated repair environment calibrated on OEM rate cards.",
        }

    per_detection_recs: List[Dict[str, Any]] = []
    total_cost = 0
    max_duration = 0.0
    action_counts: Dict[str, int] = {}
    has_severe = False
    has_structural = False

    for det in detections:
        rec = predict_detection_repair_strategy(det, vehicle_info)
        per_detection_recs.append(rec)

        if rec.get("success"):
            rec_data = rec["recommendation"]
            total_cost += rec_data["estimatedCost"]
            max_duration = max(max_duration, rec_data["estimatedDurationHours"])
            act_name = rec_data["actionName"]
            action_counts[act_name] = action_counts.get(act_name, 0) + 1

            if rec_data["actionCode"] == "INSPECTION_ESCALATION":
                has_severe = True

        part_name = str(det.get("component") or "").lower()
        if "pillar" in part_name or "chassis" in part_name or "structural" in part_name:
            has_structural = True

    # Determine primary global strategy
    if has_severe or has_structural:
        strategy_name = "Professional Inspection"
        short_reason = "Recommended professional inspection to ensure vehicle structural integrity and sensor calibration."
        primary_strategy = "Professional Safety Escalation & Comprehensive Structural Bench Alignment"
        primary_action_code = "INSPECTION_ESCALATION"
        safety_notice = short_reason
        repair_or_replace = "Inspection"
    elif "Panel Replacement (New OEM Part)" in action_counts or "Component Replacement" in action_counts:
        strategy_name = "Component Replacement"
        short_reason = "Recommended component replacement due to extensive panel deformation beyond labor repair limits."
        primary_strategy = "Panel Replacement & Adjacent Panel Blend"
        primary_action_code = "REPLACEMENT"
        safety_notice = short_reason
        repair_or_replace = "Replacement"
    elif "Panel Repair" in action_counts or "Panel Repair (Denting & Metal Shaping)" in action_counts:
        strategy_name = "Panel Repair"
        short_reason = "Recommended panel repair. Bodyshop metal reshaping restores the original profile without full part replacement."
        primary_strategy = "Conventional Bodyshop Panel Reshaping & Paint Baking"
        primary_action_code = "PANEL_REPAIR"
        safety_notice = short_reason
        repair_or_replace = "Repair"
    elif "Repainting" in action_counts:
        strategy_name = "Repainting"
        short_reason = "Recommended repainting. Computerized basecoat and clearcoat refinishing restore paint depth and corrosion protection."
        primary_strategy = "Full Panel Basecoat & UV Clearcoat Repainting"
        primary_action_code = "REPAINTING"
        safety_notice = short_reason
        repair_or_replace = "Repair"
    elif "Paintless Dent Repair (PDR)" in action_counts or "Paintless Dent Repair" in action_counts:
        strategy_name = "Paintless Dent Repair"
        short_reason = "Suitable for the detected minor dent. This option avoids repainting."
        primary_strategy = "Paintless Dent Repair (PDR) - Fast Non-Invasive Technique"
        primary_action_code = "PDR"
        safety_notice = short_reason
        repair_or_replace = "Repair"
    else:
        strategy_name = "Scratch Removal"
        short_reason = "Suitable for the detected surface scratch. Surface polishing and blending restore appearance."
        primary_strategy = "Cosmetic Surface Refinishing & Paint Restoration"
        primary_action_code = "SCRATCH_REMOVAL"
        safety_notice = short_reason
        repair_or_replace = "Repair"

    # If exactly 1 detection, inherit that detection's specific dynamic short reason, strategy name, and repairOrReplacement
    if len(per_detection_recs) == 1 and per_detection_recs[0].get("shortReason"):
        short_reason = per_detection_recs[0]["shortReason"]
        strategy_name = per_detection_recs[0].get("strategyName", strategy_name)
        repair_or_replace = per_detection_recs[0].get("repairOrReplacement", repair_or_replace)

    # Format duration
    if max_duration < 8:
        overall_duration_str = f"~{max_duration:.1f} Hours (Same Day Delivery)"
    elif max_duration <= 24:
        overall_duration_str = f"~{max_duration:.0f} Hours (1 - 2 Business Days)"
    else:
        days = round(max_duration / 8.0)
        overall_duration_str = f"~{max_duration:.0f} Hours ({days} - {days+1} Business Days)"

    return {
        "status": "OPTIMAL_RECOMMENDATION",
        "strategyName": strategy_name,
        "repairOrReplacement": repair_or_replace,
        "shortReason": short_reason,
        "reason": short_reason,
        "primaryStrategy": primary_strategy,
        "primaryActionCode": primary_action_code,
        "safetyEscalationRequired": has_severe or has_structural,
        "safetyNotice": safety_notice,
        "totalEstimatedCost": total_cost,
        "totalEstimatedCostRange": [round(total_cost * 0.85), round(total_cost * 1.15)],
        "estimatedTurnaroundHours": max_duration,
        "estimatedTurnaroundFormatted": overall_duration_str,
        "actionDistribution": action_counts,
        "detectionsCount": len(detections),
        "perDetectionRecommendations": per_detection_recs,
        "agentMetrics": agent.get_status_info(),
        "isSimulated": True,
        "simulationDisclaimer": "RL policy trained in simulated repair environment calibrated on OEM rate cards and body repair standards.",
    }
