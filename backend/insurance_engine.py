"""
Advanced Severity Assessment, Explainable AI, Image Quality Verification,
and Insurance Claim Assistance Engine with Anomaly Detection.
Complies with IRDAI motor insurance underwriting schedules.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


class ImageQualityChecker:
    """Verifies focus, illumination, and suitability of the uploaded vehicle photo."""

    @staticmethod
    def assess_quality(image: np.ndarray) -> Dict[str, Any]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        mean_brightness = float(np.mean(gray))

        is_blurry = laplacian_var < 65.0
        is_too_dark = mean_brightness < 42.0
        is_overexposed = mean_brightness > 225.0

        warnings = []
        if is_blurry:
            warnings.append(f"Image appears blurry (sharpness score: {laplacian_var:.1f}). Dents and hairline scratches may be missed.")
        if is_too_dark:
            warnings.append("Image lighting is very dark. Assessment accuracy may be degraded.")
        if is_overexposed:
            warnings.append("High glare/reflection detected on vehicle surface.")

        return {
            "is_acceptable": not (is_blurry or is_too_dark),
            "sharpness_score": round(float(laplacian_var), 1),
            "mean_brightness": round(mean_brightness, 1),
            "warnings": warnings,
        }


class PerceptualHasher:
    """Computes difference hash (dHash) and average hash (aHash) for duplicate detection."""

    @staticmethod
    def compute_dhash(image: np.ndarray, hash_size: int = 8) -> str:
        resized = cv2.resize(image, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        diff = gray[:, 1:] > gray[:, :-1]
        return "".join(["1" if b else "0" for b in diff.flatten()])

    @staticmethod
    def hamming_distance(hash1: str, hash2: str) -> int:
        if len(hash1) != len(hash2):
            return 999
        return sum(c1 != c2 for c1, c2 in zip(hash1, hash2))


class AdvancedSeverityEngine:
    """Multi-factor severity classifier with factor explainability."""

    SEVERITY_LEVELS = ["Minor", "Moderate", "Severe", "Requires Professional Inspection"]

    @classmethod
    def evaluate_severity(
        cls,
        damage_type: str,
        normalized_area: float,
        confidence: float,
        component_info: Optional[Dict[str, Any]],
        total_damage_count: int,
    ) -> Dict[str, Any]:
        factors = []
        is_structural = component_info.get("is_structural", False) if component_info else False
        comp_cat = component_info.get("component_category", "general_panel") if component_info else "general_panel"
        dtype = damage_type.lower()

        # 1. Damage Area Factor
        area_score = min(1.0, normalized_area / 45000.0)
        factors.append(f"Normalized damage area: {normalized_area:,.0f} px² ({'High' if area_score > 0.6 else ('Medium' if area_score > 0.25 else 'Low')})")

        # 2. Component Criticality Factor
        if is_structural:
            factors.append("Structural component involved (higher safety criticality)")
        else:
            factors.append(f"Component type: {comp_cat.replace('_', ' ').title()}")

        # 3. Damage Type Factor
        if "glass" in dtype or "shatter" in dtype:
            factors.append("Glass fracture detected: safety hazard requiring immediate replacement")
        elif "lamp" in dtype:
            factors.append("Lighting element damage: road legality compliance issue")
        elif "scratch" in dtype:
            factors.append("Surface coating abrasion / paint layer disruption")
        elif "dent" in dtype:
            factors.append("Sheet metal or plastic substrate deformation")

        # 4. Multi-damage cluster factor
        if total_damage_count >= 3:
            factors.append(f"Cluster impact: {total_damage_count} damage regions detected across panel")

        # Decision logic
        if is_structural and area_score > 0.7:
            severity = "Requires Professional Inspection"
            reason = "Extensive deformation across structural component requires frame alignment inspection."
        elif area_score > 0.65 or (is_structural and area_score > 0.40) or ("glass" in dtype and area_score > 0.3):
            severity = "Severe"
            reason = "Significant physical deformation or structural layer compromise."
        elif area_score > 0.22 or total_damage_count >= 3:
            severity = "Moderate"
            reason = "Substantial surface damage requiring panel beating and multi-coat refinishing."
        else:
            severity = "Minor"
            reason = "Localized superficial damage treatable with spot repair, PDR, or light touch-up."

        return {
            "severity": severity,
            "contributingFactors": factors,
            "explanation": reason,
            "confidence": round(float(confidence), 3),
            "requiresInspection": severity == "Requires Professional Inspection",
        }


class InsuranceClaimEngine:
    """
    Calculates claim settlement estimates using standard IRDAI depreciation
    and deductible rules for Indian motor insurance.
    """

    @staticmethod
    def calculate_depreciation_rate(material_type: str, vehicle_age_years: int, is_zero_dep: bool) -> float:
        if is_zero_dep:
            return 0.0

        mat = material_type.lower()
        if "glass" in mat:
            return 0.0  # Glass parts have nil depreciation
        if "plastic" in mat or "nylon" in mat or "rubber" in mat:
            return 0.50  # 50% on plastic/rubber components

        # Sheet metal age schedule
        if vehicle_age_years <= 0:
            return 0.0
        elif vehicle_age_years <= 1:
            return 0.05
        elif vehicle_age_years <= 2:
            return 0.10
        elif vehicle_age_years <= 3:
            return 0.15
        elif vehicle_age_years <= 4:
            return 0.25
        elif vehicle_age_years <= 5:
            return 0.35
        elif vehicle_age_years <= 10:
            return 0.40
        else:
            return 0.50

    @classmethod
    def estimate_claim(
        cls,
        estimated_cost_range: List[int],
        parts_cost: int,
        labor_cost: int,
        paint_cost: int,
        material_type: str,
        vehicle_age_years: int = 2,
        is_zero_dep: bool = False,
        compulsory_deductible: int = 1000,
        voluntary_deductible: int = 0,
        is_item_level: bool = False,
        component_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        total_deductible = compulsory_deductible + voluntary_deductible if not is_item_level else 0
        dep_rate = cls.calculate_depreciation_rate(material_type, vehicle_age_years, is_zero_dep)

        parts_depreciation = int(round(parts_cost * dep_rate))
        # Non-zero-dep policies apply 25% material deduction on paint costs
        paint_material_deduction = int(round(paint_cost * (0.0 if is_zero_dep else 0.25)))

        total_deductions_fixed = total_deductible + parts_depreciation + paint_material_deduction

        claim_min = max(0, estimated_cost_range[0] - total_deductions_fixed)
        claim_max = max(0, estimated_cost_range[1] - total_deductions_fixed)
        center_cost = (estimated_cost_range[0] + estimated_cost_range[1]) // 2
        eligible_center = max(0, center_cost - total_deductions_fixed)
        customer_payable_center = max(0, center_cost - eligible_center)
        customer_payable_min = max(0, estimated_cost_range[0] - claim_max)
        customer_payable_max = max(0, estimated_cost_range[1] - claim_min)

        # Generate concise Explainable AI reason for UI
        dep_pct = int(round(dep_rate * 100))
        comp_str = component_name or "component"
        mat_lower = material_type.lower()
        if is_zero_dep:
            short_expl = f"Zero-depreciation policy covers 100% of {comp_str} parts and labour with nil material depreciation."
        elif "glass" in mat_lower:
            short_expl = f"Glass replacement covered at 100% with nil depreciation under IRDAI schedules; fitment labour covered in full."
        elif parts_cost > 0 and ("plastic" in mat_lower or "rubber" in mat_lower):
            short_expl = f"50% IRDAI plastic depreciation deducted (Rs. {parts_depreciation:,}); 100% labour covered for {comp_str}."
        elif parts_cost > 0:
            short_expl = f"{dep_pct}% age-based metal depreciation deducted (Rs. {parts_depreciation:,}); 100% labour covered for {comp_str}."
        elif paint_cost > 0:
            short_expl = f"Panel repair labour covered at 100% with standard 25% paint material schedule deduction (Rs. {paint_material_deduction:,})."
        else:
            short_expl = f"Repair labour covered at 100% under standard comprehensive insurance policy."

        return {
            "estimatedClaimRange": [claim_min, claim_max],
            "eligibleClaimAmount": eligible_center,
            "customerPayable": customer_payable_center,
            "customerPayableRange": [customer_payable_min, customer_payable_max],
            "grossEstimatedRepair": estimated_cost_range,
            "deductibleApplied": total_deductible,
            "partsDepreciation": parts_depreciation,
            "paintMaterialDeduction": paint_material_deduction,
            "isZeroDepPolicy": is_zero_dep,
            "depreciationRatePercentage": dep_pct,
            "claimExplanation": short_expl,
            "policyConditions": (
                f"{'Zero-Depreciation Add-on Active (Nil depreciation on parts)' if is_zero_dep else f'Standard Comprehensive ({dep_pct}% depreciation on {material_type})'}. "
                f"Compulsory deductible: Rs. {compulsory_deductible}, Voluntary: Rs. {voluntary_deductible}."
            ),
            "verificationItems": [
                "Physical inspection by insurance surveyor / AI claim approval",
                "Original invoice of replacement parts",
                "Valid Registration Certificate (RC) & Driving Licence",
            ],
        }
