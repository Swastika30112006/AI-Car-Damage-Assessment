"""
Vehicle Component Detection, Registration, and Spatial Damage Mapping Engine.
Maps detected damage regions (dents, scratches, cracks, etc.) to vehicle components
(bonnet, bumpers, doors, fenders, windshield, lamps, wheels, mirrors) using
precise spatial intersection-over-area (IoA) calculations.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class VehicleComponent:
    id: str
    name: str
    category: str  # body_panel, glass, lighting, wheel, trim
    is_structural: bool = False
    material_type: str = "sheet_metal"  # sheet_metal, plastic, glass, rubber, alloy
    typical_labor_hours: float = 2.0


# Standard Component Registry for automotive assessment
STANDARD_VEHICLE_COMPONENTS: Dict[str, VehicleComponent] = {
    "front_bumper": VehicleComponent("front_bumper", "Front Bumper", "body_panel", False, "plastic", 2.5),
    "rear_bumper": VehicleComponent("rear_bumper", "Rear Bumper", "body_panel", False, "plastic", 2.5),
    "bonnet": VehicleComponent("bonnet", "Bonnet / Hood", "body_panel", False, "sheet_metal", 3.0),
    "front_left_door": VehicleComponent("front_left_door", "Front Left Door", "body_panel", False, "sheet_metal", 3.5),
    "front_right_door": VehicleComponent("front_right_door", "Front Right Door", "body_panel", False, "sheet_metal", 3.5),
    "rear_left_door": VehicleComponent("rear_left_door", "Rear Left Door", "body_panel", False, "sheet_metal", 3.0),
    "rear_right_door": VehicleComponent("rear_right_door", "Rear Right Door", "body_panel", False, "sheet_metal", 3.0),
    "left_front_fender": VehicleComponent("left_front_fender", "Left Front Fender", "body_panel", False, "sheet_metal", 2.5),
    "right_front_fender": VehicleComponent("right_front_fender", "Right Front Fender", "body_panel", False, "sheet_metal", 2.5),
    "left_rear_quarter_panel": VehicleComponent("left_rear_quarter_panel", "Left Rear Quarter Panel", "body_panel", True, "sheet_metal", 4.5),
    "right_rear_quarter_panel": VehicleComponent("right_rear_quarter_panel", "Right Rear Quarter Panel", "body_panel", True, "sheet_metal", 4.5),
    "roof": VehicleComponent("roof", "Roof Panel", "body_panel", True, "sheet_metal", 5.0),
    "boot": VehicleComponent("boot", "Boot / Tailgate", "body_panel", False, "sheet_metal", 3.0),
    "windshield": VehicleComponent("windshield", "Front Windshield", "glass", True, "glass", 2.5),
    "rear_windshield": VehicleComponent("rear_windshield", "Rear Windshield", "glass", False, "glass", 2.0),
    "headlight": VehicleComponent("headlight", "Headlight Assembly", "lighting", False, "plastic", 1.2),
    "tail_light": VehicleComponent("tail_light", "Tail Light Assembly", "lighting", False, "plastic", 1.0),
    "side_mirror": VehicleComponent("side_mirror", "Side Mirror", "trim", False, "plastic", 0.8),
    "wheel": VehicleComponent("wheel", "Wheel / Alloy Rim & Tyre", "wheel", False, "alloy", 1.0),
    "grille": VehicleComponent("grille", "Front Radiator Grille", "trim", False, "plastic", 1.2),
}


class ComponentDamageMapper:
    """
    Computes spatial overlap between damage regions and identified vehicle components.
    Provides fallback geometric component estimation if deep detector is unavailable.
    """

    UNCERTAIN_COMPONENT_MSG = "Vehicle component could not be identified confidently."

    def __init__(self, min_ioa_threshold: float = 0.25):
        self.min_ioa_threshold = min_ioa_threshold

    @staticmethod
    def calculate_box_ioa(box_damage: Tuple[int, int, int, int], box_comp: Tuple[int, int, int, int]) -> float:
        """Calculates Intersection over Damage Area (IoA)."""
        dx1, dy1, dx2, dy2 = box_damage
        cx1, cy1, cx2, cy2 = box_comp

        ix1 = max(dx1, cx1)
        iy1 = max(dy1, cy1)
        ix2 = min(dx2, cx2)
        iy2 = min(dy2, cy2)

        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0

        inter_area = (ix2 - ix1) * (iy2 - iy1)
        damage_area = max(1, (dx2 - dx1) * (dy2 - dy1))
        return float(inter_area) / float(damage_area)

    @staticmethod
    def calculate_mask_ioa(damage_mask: np.ndarray, component_mask: np.ndarray) -> float:
        """Calculates precise pixel-wise Intersection over Damage Area."""
        damage_pixels = np.count_nonzero(damage_mask)
        if damage_pixels == 0:
            return 0.0
        intersection = np.logical_and(damage_mask > 0, component_mask > 0)
        inter_pixels = np.count_nonzero(intersection)
        return float(inter_pixels) / float(damage_pixels)

    def map_damage_to_components(
        self,
        damage_box: Tuple[int, int, int, int],
        damage_mask: Optional[np.ndarray],
        detected_components: List[Dict[str, Any]],
        img_width: int,
        img_height: int,
    ) -> Dict[str, Any]:
        """
        Maps a detected damage to the best matching vehicle component based on spatial overlap.
        """
        best_match = None
        max_overlap = 0.0

        for comp in detected_components:
            comp_box = comp.get("box")
            comp_mask = comp.get("mask")

            if damage_mask is not None and comp_mask is not None and comp_mask.shape == damage_mask.shape:
                overlap = self.calculate_mask_ioa(damage_mask, comp_mask)
            elif comp_box:
                overlap = self.calculate_box_ioa(damage_box, comp_box)
            else:
                overlap = 0.0

            if overlap > max_overlap and overlap >= self.min_ioa_threshold:
                max_overlap = overlap
                best_match = comp

        if best_match:
            comp_id = best_match.get("component_id", "unknown")
            comp_info = STANDARD_VEHICLE_COMPONENTS.get(comp_id)
            return {
                "component_id": comp_id,
                "component_name": comp_info.name if comp_info else best_match.get("name", comp_id.replace("_", " ").title()),
                "component_category": comp_info.category if comp_info else "general_panel",
                "is_structural": comp_info.is_structural if comp_info else False,
                "material_type": comp_info.material_type if comp_info else "sheet_metal",
                "mapping_confidence": round(float(max_overlap * best_match.get("confidence", 0.85)), 3),
                "mapping_overlap_ioa": round(float(max_overlap), 3),
                "is_confident": True,
                "status_message": None,
            }

        # If no trained component mask overlapped, execute conservative perspective spatial partition
        fallback_comp = self._estimate_fallback_zone(damage_box, img_width, img_height)
        if fallback_comp:
            return fallback_comp

        return {
            "component_id": "unidentified",
            "component_name": self.UNCERTAIN_COMPONENT_MSG,
            "component_category": "unknown",
            "is_structural": False,
            "material_type": "unknown",
            "mapping_confidence": 0.0,
            "mapping_overlap_ioa": 0.0,
            "is_confident": False,
            "status_message": self.UNCERTAIN_COMPONENT_MSG,
        }

    def _estimate_fallback_zone(
        self, damage_box: Tuple[int, int, int, int], img_width: int, img_height: int
    ) -> Optional[Dict[str, Any]]:
        """
        Carefully infers high-probability vehicle zones based on calibrated visual geometry
        when explicit component model detections are below threshold.
        """
        x1, y1, x2, y2 = damage_box
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0

        rel_x = cx / max(1, img_width)
        rel_y = cy / max(1, img_height)
        box_area_ratio = ((x2 - x1) * (y2 - y1)) / float(max(1, img_width * img_height))

        # Bottom 20% of image with broad width is typically bumper region
        if rel_y > 0.72:
            comp_id = "front_bumper" if rel_x < 0.65 else "rear_bumper"
            comp_info = STANDARD_VEHICLE_COMPONENTS[comp_id]
            return {
                "component_id": comp_id,
                "component_name": f"{comp_info.name} (Estimated from zone)",
                "component_category": comp_info.category,
                "is_structural": False,
                "material_type": comp_info.material_type,
                "mapping_confidence": 0.45,
                "mapping_overlap_ioa": 0.40,
                "is_confident": False,  # Transparently marks as low-confidence estimate
                "status_message": "Estimated from spatial zone; component detection model uncertain.",
            }

        # Central high area is typically bonnet / hood
        if 0.30 <= rel_y <= 0.65 and 0.25 <= rel_x <= 0.75:
            comp_id = "bonnet"
            comp_info = STANDARD_VEHICLE_COMPONENTS[comp_id]
            return {
                "component_id": comp_id,
                "component_name": f"{comp_info.name} (Estimated from zone)",
                "component_category": comp_info.category,
                "is_structural": False,
                "material_type": comp_info.material_type,
                "mapping_confidence": 0.40,
                "mapping_overlap_ioa": 0.35,
                "is_confident": False,
                "status_message": "Estimated from spatial zone; component detection model uncertain.",
            }

        # Sides are side panels / doors
        if 0.35 <= rel_y <= 0.75:
            comp_id = "front_left_door" if rel_x < 0.5 else "front_right_door"
            comp_info = STANDARD_VEHICLE_COMPONENTS[comp_id]
            return {
                "component_id": comp_id,
                "component_name": f"Side Panel / Door (Estimated)",
                "component_category": comp_info.category,
                "is_structural": False,
                "material_type": "sheet_metal",
                "mapping_confidence": 0.35,
                "mapping_overlap_ioa": 0.30,
                "is_confident": False,
                "status_message": "Estimated from spatial zone; component detection model uncertain.",
            }

        return None
