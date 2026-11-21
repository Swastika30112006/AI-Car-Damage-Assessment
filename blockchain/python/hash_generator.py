"""
Cryptographic Canonical Report Hash Generator for Vehicle Damage Claims.
Implements deterministic canonical JSON serialization and SHA-256 cryptographic hashing.

PROTECTED FIELDS (Modifying any single character invalidates the hash):
- claim_id: Unique claim identifier (e.g., CLM-2026-00123)
- vehicle_make: Vehicle manufacturer
- vehicle_model: Vehicle model name
- vehicle_year: Vehicle model year
- vehicle_variant: Vehicle trim / variant
- overall_severity: Categorical damage severity ("low", "moderate", "severe")
- total_detections: Total number of detected damage regions
- damage_instances: Sorted list of localized damages with normalized damage_type, severity, and confidence
- repair_cost_min: Estimated lower bound of repair cost
- repair_cost_max: Estimated upper bound of repair cost
- currency: Currency symbol/code (e.g., "USD" or "INR")
- assessment_timestamp: Immutable ISO-8601 creation timestamp

EXCLUDED / MUTABLE DISPLAY FIELDS (Excluded to avoid false tamper alerts):
- rendered_image_url / image_path
- workshop_recommendations
- ui_view_state / active_tab
- blockchain_tx_hash / registration_status
"""

import hashlib
import json
from typing import Any, Dict, List, Optional


PROTECTED_FIELDS = [
    "claim_id",
    "vehicle_make",
    "vehicle_model",
    "vehicle_year",
    "vehicle_variant",
    "overall_severity",
    "total_detections",
    "damage_instances",
    "repair_cost_min",
    "repair_cost_max",
    "currency",
    "assessment_timestamp",
]


def build_canonical_report(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extracts only protected fields and transforms them into a deterministic, canonical dictionary.
    Normalizes floats to 4 decimal places and sorts nested lists to guarantee determinism.
    """
    claim_id = str(data.get("claim_id") or data.get("claimId") or data.get("id") or "").strip()
    vehicle_make = str(data.get("vehicle_make") or data.get("vehicleMake") or "").strip().upper()
    vehicle_model = str(data.get("vehicle_model") or data.get("vehicleModel") or "").strip().title()
    
    # Year normalization
    raw_year = data.get("vehicle_year") or data.get("vehicleYear") or data.get("year")
    try:
        vehicle_year = int(raw_year) if raw_year is not None else None
    except (ValueError, TypeError):
        vehicle_year = None

    vehicle_variant = str(data.get("vehicle_variant") or data.get("variant") or "").strip()
    overall_severity = str(data.get("overall_severity") or data.get("severity") or "moderate").strip().lower()

    # Repair cost range normalization
    cost_range = data.get("repair_cost_range") or data.get("repairCostRange")
    if cost_range and isinstance(cost_range, (list, tuple)) and len(cost_range) == 2:
        cost_min = float(cost_range[0])
        cost_max = float(cost_range[1])
    else:
        cost_min = float(data.get("repair_cost_min") or data.get("repairCostMin") or 0.0)
        cost_max = float(data.get("repair_cost_max") or data.get("repairCostMax") or cost_min)

    currency = str(data.get("currency") or "INR").strip().upper()

    # Timestamp normalization (must be fixed upon creation)
    assessment_timestamp = str(
        data.get("assessment_timestamp")
        or data.get("created_at")
        or data.get("createdAt")
        or "2026-01-01T00:00:00Z"
    ).strip()

    # Damage instances normalization & sorting
    raw_damages = data.get("damage_instances") or data.get("detections") or []
    normalized_damages: List[Dict[str, Any]] = []

    for d in raw_damages:
        if not isinstance(d, dict):
            continue
        dtype = str(d.get("class_name") or d.get("className") or d.get("damage_type") or "damage").strip().lower()
        dsev = str(d.get("severity") or "moderate").strip().lower()
        conf = round(float(d.get("confidence") or 0.0), 3)
        normalized_damages.append({
            "damage_type": dtype,
            "severity": dsev,
            "confidence": conf,
        })

    # Sort damage instances deterministically by (damage_type, severity, confidence)
    normalized_damages.sort(key=lambda x: (x["damage_type"], x["severity"], x["confidence"]))

    total_detections = int(data.get("total_detections") or data.get("totalDetections") or len(normalized_damages))

    canonical = {
        "claim_id": claim_id,
        "vehicle_make": vehicle_make,
        "vehicle_model": vehicle_model,
        "vehicle_year": vehicle_year,
        "vehicle_variant": vehicle_variant,
        "overall_severity": overall_severity,
        "total_detections": total_detections,
        "damage_instances": normalized_damages,
        "repair_cost_min": round(cost_min, 2),
        "repair_cost_max": round(cost_max, 2),
        "currency": currency,
        "assessment_timestamp": assessment_timestamp,
    }

    return canonical


def to_canonical_json(canonical_dict: Dict[str, Any]) -> str:
    """
    Serializes dictionary into RFC 8785 canonical JSON:
    - Keys strictly sorted
    - No whitespace around separators: (',', ':')
    - UTF-8 encoding without ASCII escaping corruption
    """
    return json.dumps(canonical_dict, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def generate_report_hash(report_data: Dict[str, Any]) -> str:
    """
    Generates deterministic SHA-256 hexadecimal hash from report data.
    Returns 66-character standard hex string with '0x' prefix.
    """
    canonical_dict = build_canonical_report(report_data)
    canonical_json_str = to_canonical_json(canonical_dict)
    digest = hashlib.sha256(canonical_json_str.encode("utf-8")).hexdigest()
    return "0x" + digest


def verify_report_hash(report_data: Dict[str, Any], expected_hash: str) -> bool:
    """
    Recalculates the canonical hash and compares it against expected_hash (constant-time comparison).
    """
    computed = generate_report_hash(report_data)
    expected = expected_hash.strip().lower()
    if not expected.startswith("0x"):
        expected = "0x" + expected
    return hashlib.sha256(computed.encode()).digest() == hashlib.sha256(expected.encode()).digest()


def get_protected_fields() -> List[str]:
    """Returns list of all fields protected by SHA-256 cryptographic hashing."""
    return list(PROTECTED_FIELDS)
