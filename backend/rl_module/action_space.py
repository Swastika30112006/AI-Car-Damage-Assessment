"""
Action Space and Eligibility Rules for Intelligent Vehicle Repair Recommendation.

Defines the 5 canonical repair strategies and their technical eligibility rules.
Enforces automotive body repair standards and safety constraints.
"""

from typing import Any, Dict, List, Tuple


# Canonical Repair Action IDs
ACTION_PDR = 0
ACTION_PANEL_REPAIR = 1
ACTION_SCRATCH_REMOVAL = 2
ACTION_PANEL_REPLACEMENT = 3
ACTION_PROFESSIONAL_INSPECTION = 4

ACTIONS = [
    ACTION_PDR,
    ACTION_PANEL_REPAIR,
    ACTION_SCRATCH_REMOVAL,
    ACTION_PANEL_REPLACEMENT,
    ACTION_PROFESSIONAL_INSPECTION,
]

ACTION_METADATA: Dict[int, Dict[str, Any]] = {
    ACTION_PDR: {
        "id": ACTION_PDR,
        "name": "Paintless Dent Repair (PDR)",
        "code": "PDR",
        "category": "Non-Invasive Cold Metal Work",
        "description": "Specialized metal manipulation using precision rods from behind the panel. Preserves factory OEM paint finish without sanding, filler, or repainting.",
        "typical_duration_hours": (2.0, 4.5),
        "cost_multiplier": 0.40,
        "preserves_oem_paint": True,
        "invasive": False,
        "safety_level": "Safe for minor non-creased surface dings",
    },
    ACTION_PANEL_REPAIR: {
        "id": ACTION_PANEL_REPAIR,
        "name": "Panel Repair (Denting & Metal Shaping)",
        "code": "PANEL_REPAIR",
        "category": "Conventional Bodyshop Metalwork",
        "description": "Standard bodyshop repair involving stud puller dent removal, dolly shaping, primer surfacer, color matching basecoat, and UV clearcoat bake.",
        "typical_duration_hours": (12.0, 32.0),
        "cost_multiplier": 0.85,
        "preserves_oem_paint": False,
        "invasive": True,
        "safety_level": "Certified for moderate panel deformities without structural tear",
    },
    ACTION_SCRATCH_REMOVAL: {
        "id": ACTION_SCRATCH_REMOVAL,
        "name": "Scratch Removal & Surface Repainting",
        "code": "SCRATCH_REPAINT",
        "category": "Paint Finishing & Spot Blend",
        "description": "Multi-stage wet sanding, compounding, orbital polishing for clearcoat scratches, or localized panel blend and clearcoat application for basecoat scratches.",
        "typical_duration_hours": (3.5, 12.0),
        "cost_multiplier": 0.50,
        "preserves_oem_paint": False,
        "invasive": False,
        "safety_level": "Cosmetic clearcoat and basecoat restoration",
    },
    ACTION_PANEL_REPLACEMENT: {
        "id": ACTION_PANEL_REPLACEMENT,
        "name": "Panel Replacement (New OEM Part)",
        "code": "REPLACEMENT",
        "category": "Component Replacement",
        "description": "Removal of compromised part and installation of brand-new OEM or certified recycled panel, followed by factory-spec electrostatic painting and alignment.",
        "typical_duration_hours": (24.0, 48.0),
        "cost_multiplier": 1.75,
        "preserves_oem_paint": False,
        "invasive": True,
        "safety_level": "Restores factory structural safety when repair is compromised",
    },
    ACTION_PROFESSIONAL_INSPECTION: {
        "id": ACTION_PROFESSIONAL_INSPECTION,
        "name": "Professional Inspection & Structural Escalation",
        "code": "INSPECTION_ESCALATION",
        "category": "Safety Diagnostic & Bench Alignment",
        "description": "Comprehensive safety escalation: 3D laser chassis alignment, electronic ADAS sensor/radar recalibration, ultrasonic weld verification, and frame pull diagnosis.",
        "typical_duration_hours": (4.0, 8.0),
        "cost_multiplier": 0.35,
        "preserves_oem_paint": True,
        "invasive": False,
        "safety_level": "Safety-critical diagnostic requirement before major teardown",
    },
}


def is_action_eligible(
    damage_type: str,
    severity: str,
    part: str,
    vehicle_category: str,
    action_id: int,
) -> Tuple[bool, str]:
    """
    Enforces technical suitability and automotive safety standards.
    Returns (is_eligible, reason_explanation).
    """
    dtype = damage_type.lower().strip()
    sev = severity.lower().strip()
    p = part.lower().strip()

    # Rule 1: Severe damage or Structural components MUST have Professional Inspection as primary/mandatory
    is_structural_part = p in ["structural", "pillar", "chassis", "frame", "crumple_zone"]
    is_severe = sev == "severe"

    if action_id == ACTION_PDR:
        # PDR is strictly for minor dents on sheet metal panels where paint is unbroken
        if dtype != "dent":
            return False, "PDR is physically unsuitable for non-dent damage (scratches, cracks, or shatter)."
        if is_severe:
            return False, "PDR cannot reverse severe metal creasing or deep panel stretching."
        if p in ["bumper", "plastic", "trim"]:
            return False, "PDR tools are designed for metal body panels, not flexible thermoplastic bumpers."
        if is_structural_part:
            return False, "PDR cannot be performed on structural reinforcements or high-strength steel pillars."
        if sev == "moderate":
            # Only allowed if not structural and small area
            return False, "Moderate dents typically stretch the metal matrix beyond paintless tolerance."
        return True, "Eligible: Minor sheet metal dent with intact factory paint."

    elif action_id == ACTION_SCRATCH_REMOVAL:
        if dtype not in ["scratch", "scuff", "paint_chip"]:
            return False, "Scratch removal cannot fix physical panel deformations, dents, or tears."
        if is_severe:
            return False, "Severe damage involves deep underlying metal deformation beyond surface polishing/blending."
        if is_structural_part:
            return False, "Structural components require integrity diagnostics, not cosmetic scratch repair."
        return True, "Eligible: Surface clearcoat or basecoat scratch restoration."

    elif action_id == ACTION_PANEL_REPAIR:
        if dtype in ["crack", "glass_breakage", "shatter"]:
            return False, "Cracked or shattered components cannot be reshaped; replacement is necessary."
        if is_severe:
            return False, "Severe damage involves deep structural compromise beyond conventional panel reshaping; requires professional inspection or replacement."
        if is_structural_part:
            return False, "Structural components cannot be repaired with manual panel shaping; requires frame bench inspection."
        if dtype == "scratch" and sev == "minor":
            # Excessive over-repair
            return False, "Full panel dent repair is excessive and unnecessarily invasive for superficial minor scratches."
        return True, "Eligible: Conventional panel metal reshaping and refinishing."

    elif action_id == ACTION_PANEL_REPLACEMENT:
        if is_structural_part:
            return False, "Structural frame and pillar components cannot be routinely replaced; mandatory laser bench inspection is required."
        if sev == "minor" and dtype in ["scratch", "dent"]:
            # Extreme waste and cost inflation
            return False, "Panel replacement is unjustified and uneconomical for minor cosmetic dents or scratches."
        return True, "Eligible: Panel replacement is indicated for severe or non-repairable deformation."

    elif action_id == ACTION_PROFESSIONAL_INSPECTION:
        # Professional inspection is ALWAYS valid for severe or structural damage
        if is_severe or is_structural_part:
            return True, "Mandatory safety escalation: Severe impact requires ADAS/chassis laser measurement."
        if sev == "moderate" and p in ["bumper", "hood"]:
            # Sensor areas
            return True, "Recommended safety check: ADAS radar / parking sensor bracket alignment verification."
        if sev == "minor":
            return False, "Formal bench diagnostic escalation is unwarranted for superficial minor cosmetic damage."
        return True, "Eligible: Secondary inspection."

    return False, "Action not recognized in repair catalog."


def get_eligible_actions(
    damage_type: str,
    severity: str,
    part: str,
    vehicle_category: str,
) -> List[int]:
    """Returns list of action IDs that pass automotive eligibility constraints."""
    eligible = []
    for a in ACTIONS:
        ok, _ = is_action_eligible(damage_type, severity, part, vehicle_category, a)
        if ok:
            eligible.append(a)
    # Fallback safety guarantee: if empty, always allow professional inspection or panel repair
    if not eligible:
        eligible = [ACTION_PROFESSIONAL_INSPECTION]
    return eligible
