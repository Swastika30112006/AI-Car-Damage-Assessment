"""
Action Space and Eligibility Rules for Intelligent Vehicle Repair Recommendation.

Defines the 6 canonical repair strategies and their technical eligibility rules:
1. Paintless dent repair
2. Scratch removal
3. Panel repair
4. Repainting
5. Component replacement
6. Professional inspection

Enforces automotive body repair standards, safety constraints, and repair/replace decisions.
"""

from typing import Any, Dict, List, Tuple


# Canonical Repair Action IDs
ACTION_PDR = 0
ACTION_SCRATCH_REMOVAL = 1
ACTION_PANEL_REPAIR = 2
ACTION_REPAINTING = 3
ACTION_COMPONENT_REPLACEMENT = 4
ACTION_PROFESSIONAL_INSPECTION = 5

ACTIONS = [
    ACTION_PDR,
    ACTION_SCRATCH_REMOVAL,
    ACTION_PANEL_REPAIR,
    ACTION_REPAINTING,
    ACTION_COMPONENT_REPLACEMENT,
    ACTION_PROFESSIONAL_INSPECTION,
]

ACTION_SIMPLIFIED_NAMES: Dict[int, str] = {
    ACTION_PDR: "Paintless Dent Repair",
    ACTION_SCRATCH_REMOVAL: "Scratch Removal",
    ACTION_PANEL_REPAIR: "Panel Repair",
    ACTION_REPAINTING: "Repainting",
    ACTION_COMPONENT_REPLACEMENT: "Component Replacement",
    ACTION_PROFESSIONAL_INSPECTION: "Professional Inspection",
}

ACTION_METADATA: Dict[int, Dict[str, Any]] = {
    ACTION_PDR: {
        "id": ACTION_PDR,
        "name": "Paintless Dent Repair (PDR)",
        "simplified_name": "Paintless Dent Repair",
        "code": "PDR",
        "category": "Non-Invasive Cold Metal Work",
        "repair_or_replace": "Repair",
        "description": "Specialized metal manipulation using precision rods from behind the panel. Preserves factory OEM paint finish without sanding, filler, or repainting.",
        "typical_duration_hours": (2.0, 4.5),
        "cost_multiplier": 0.40,
        "preserves_oem_paint": True,
        "invasive": False,
        "safety_level": "Safe for minor non-creased surface dings",
    },
    ACTION_SCRATCH_REMOVAL: {
        "id": ACTION_SCRATCH_REMOVAL,
        "name": "Scratch Removal",
        "simplified_name": "Scratch Removal",
        "code": "SCRATCH_REMOVAL",
        "category": "Cosmetic Paint Restoration",
        "repair_or_replace": "Repair",
        "description": "Multi-stage wet sanding, compounding, and orbital polishing for clearcoat scratches and scuffs without full repainting.",
        "typical_duration_hours": (2.0, 5.0),
        "cost_multiplier": 0.35,
        "preserves_oem_paint": True,
        "invasive": False,
        "safety_level": "Cosmetic clearcoat surface restoration",
    },
    ACTION_PANEL_REPAIR: {
        "id": ACTION_PANEL_REPAIR,
        "name": "Panel Repair",
        "simplified_name": "Panel Repair",
        "code": "PANEL_REPAIR",
        "category": "Conventional Bodyshop Metalwork",
        "repair_or_replace": "Repair",
        "description": "Bodyshop stud-pulling, metal contour reshaping, and surface leveling for moderate dents before spot finishing.",
        "typical_duration_hours": (8.0, 20.0),
        "cost_multiplier": 0.75,
        "preserves_oem_paint": False,
        "invasive": True,
        "safety_level": "Certified for moderate panel deformities without structural tear",
    },
    ACTION_REPAINTING: {
        "id": ACTION_REPAINTING,
        "name": "Repainting",
        "simplified_name": "Repainting",
        "code": "REPAINTING",
        "category": "Full Panel Refinishing",
        "repair_or_replace": "Repair",
        "description": "Professional paint booth surface preparation, computerized OEM color-matched basecoat application, and UV-cured clearcoat baking.",
        "typical_duration_hours": (6.0, 16.0),
        "cost_multiplier": 0.65,
        "preserves_oem_paint": False,
        "invasive": False,
        "safety_level": "Surface paint depth and corrosion protection restoration",
    },
    ACTION_COMPONENT_REPLACEMENT: {
        "id": ACTION_COMPONENT_REPLACEMENT,
        "name": "Component Replacement",
        "simplified_name": "Component Replacement",
        "code": "REPLACEMENT",
        "category": "OEM Part Replacement",
        "repair_or_replace": "Replacement",
        "description": "Removal of compromised part and installation of brand-new OEM or certified replacement component, followed by factory-spec painting and alignment.",
        "typical_duration_hours": (16.0, 36.0),
        "cost_multiplier": 1.65,
        "preserves_oem_paint": False,
        "invasive": True,
        "safety_level": "Restores factory structural safety when repair is compromised",
    },
    ACTION_PROFESSIONAL_INSPECTION: {
        "id": ACTION_PROFESSIONAL_INSPECTION,
        "name": "Professional Inspection",
        "simplified_name": "Professional Inspection",
        "code": "INSPECTION_ESCALATION",
        "category": "Safety Diagnostic & Bench Alignment",
        "repair_or_replace": "Inspection",
        "description": "Comprehensive safety escalation: 3D laser chassis alignment, electronic ADAS sensor/radar recalibration, ultrasonic weld verification, and frame diagnosis.",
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

    is_structural_part = p in ["structural", "pillar", "chassis", "frame", "crumple_zone"]
    is_severe = sev == "severe"

    if action_id == ACTION_PDR:
        if dtype != "dent":
            return False, "PDR is physically unsuitable for non-dent damage (scratches, cracks, or shatter)."
        if is_severe:
            return False, "PDR cannot reverse severe metal creasing or deep panel stretching."
        if p in ["bumper", "plastic", "trim"]:
            return False, "PDR tools are designed for metal body panels, not flexible thermoplastic bumpers."
        if is_structural_part:
            return False, "PDR cannot be performed on structural reinforcements or high-strength steel pillars."
        if sev == "moderate":
            return False, "Moderate dents typically stretch the metal matrix beyond paintless tolerance."
        return True, "Eligible: Minor sheet metal dent with intact factory paint."

    elif action_id == ACTION_SCRATCH_REMOVAL:
        if dtype not in ["scratch", "scuff", "paint_chip"]:
            return False, "Scratch removal cannot fix physical panel deformations, dents, or tears."
        if is_severe or sev == "moderate":
            return False, "Scratch removal is insufficient for moderate or severe scratches penetrating beyond clearcoat; requires panel repair or repainting."
        if is_structural_part:
            return False, "Structural components require integrity diagnostics, not cosmetic scratch repair."
        return True, "Eligible: Surface clearcoat scratch restoration."

    elif action_id == ACTION_PANEL_REPAIR:
        if dtype in ["crack", "glass_breakage", "shatter"]:
            return False, "Cracked or shattered components cannot be reshaped; replacement is necessary."
        if is_severe:
            return False, "Severe damage involves deep structural compromise beyond panel reshaping; requires replacement or inspection."
        if is_structural_part:
            return False, "Structural components cannot be repaired with manual panel shaping; requires frame bench inspection."
        if dtype == "scratch" and sev == "minor":
            return False, "Full panel dent repair is excessive and unnecessarily invasive for superficial minor scratches."
        return True, "Eligible: Conventional panel metal reshaping and refinishing."

    elif action_id == ACTION_REPAINTING:
        if dtype in ["crack", "glass_breakage"]:
            return False, "Cracked or shattered panels require component replacement, not repainting."
        if is_structural_part:
            return False, "Structural components require alignment inspection, not surface repainting."
        if is_severe:
            return False, "Severe damage requires component replacement rather than surface repainting alone."
        return True, "Eligible: Full panel primer, color coat, and clearcoat refinishing."

    elif action_id == ACTION_COMPONENT_REPLACEMENT:
        if is_structural_part:
            return False, "Structural frame and pillar components require mandatory laser bench inspection before replacement."
        if sev == "minor" and dtype in ["scratch", "dent"]:
            return False, "Panel replacement is unjustified and uneconomical for minor cosmetic dents or scratches."
        return True, "Eligible: Component replacement is indicated for severe or non-repairable deformation."

    elif action_id == ACTION_PROFESSIONAL_INSPECTION:
        if is_severe or is_structural_part:
            return True, "Mandatory safety escalation: Severe impact requires ADAS/chassis laser measurement."
        if sev == "moderate" and p in ["bumper", "hood"]:
            return True, "Recommended safety check: ADAS radar / sensor alignment verification."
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
    if not eligible:
        eligible = [ACTION_PROFESSIONAL_INSPECTION]
    return eligible
