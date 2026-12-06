"""
Intelligent Vehicle Repair Recommendation Agent.

Wraps the trained Tabular Q-Learning policy to provide safety-first,
action-eligible repair recommendations based on YOLO/ANN/Vehicle catalog inputs.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.rl_module.action_space import (
    ACTION_METADATA,
    ACTIONS,
    get_eligible_actions,
    is_action_eligible,
)
from backend.rl_module.q_learning import QLearningAgent
from backend.rl_module.state_space import (
    TOTAL_STATES,
    decode_state,
    encode_state,
    get_state_key,
    normalize_damage_type,
    normalize_part,
    normalize_severity,
    normalize_vehicle_category,
)

SAVED_MODELS_DIR = Path(__file__).resolve().parent / "saved_models"
Q_TABLE_FILE = SAVED_MODELS_DIR / "q_table.json"
METRICS_FILE = SAVED_MODELS_DIR / "training_metrics.json"


class RepairRecommendationAgent:
    def __init__(self, model_path: Optional[Path] = None):
        self.model_path = model_path or Q_TABLE_FILE
        self.agent = QLearningAgent(num_states=TOTAL_STATES, num_actions=len(ACTIONS))
        self.is_trained = False
        self.metrics: Dict[str, Any] = {}

        self._load_agent()

    def _load_agent(self):
        """Loads trained Q-table and metrics from disk."""
        if self.model_path.exists():
            success = self.agent.load(self.model_path)
            self.is_trained = success
        else:
            self.is_trained = False

        if METRICS_FILE.exists():
            try:
                with open(METRICS_FILE, "r", encoding="utf-8") as f:
                    self.metrics = json.load(f)
            except Exception:
                self.metrics = {}

    def get_status_info(self) -> Dict[str, Any]:
        """Returns agent status, training metrics, and hyperparameters for UI and API."""
        return {
            "status": "trained" if self.is_trained else "untrained",
            "isTrained": self.is_trained,
            "algorithm": "Tabular Q-Learning (Epsilon-Greedy Exploration with Multi-Objective Reward)",
            "stateSpaceSize": TOTAL_STATES,
            "actionSpaceSize": len(ACTIONS),
            "hyperparameters": self.metrics.get(
                "hyperparameters",
                {
                    "learning_rate": self.agent.learning_rate,
                    "discount_factor": self.agent.discount_factor,
                    "initial_epsilon": self.agent.initial_epsilon,
                    "min_epsilon": self.agent.min_epsilon,
                    "epsilon_decay": self.agent.epsilon_decay,
                },
            ),
            "trainingEpisodes": self.metrics.get("episodes_trained", self.agent.training_episodes),
            "initialRewardAvg": self.metrics.get("initial_reward_avg", 0.0),
            "finalRewardAvg": self.metrics.get("final_reward_avg", 0.0),
            "rewardImprovement": self.metrics.get("reward_improvement", 0.0),
            "actionDistribution": self.metrics.get("action_distribution", {}),
            "chartData": self.metrics.get("chart_data", {}),
        }

    def recommend_repair(
        self,
        damage_type: str,
        severity: str,
        part: str,
        vehicle_category: str = "suv",
        part_baseline_price: Optional[float] = None,
        segment_multiplier: Optional[float] = None,
        hourly_labor_rate: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Recommends optimal repair action for given damage state using trained Q-policy.
        Filters by safety eligibility so hazardous repairs are never recommended.
        """
        # Fallback check for missing inputs
        if not damage_type or not severity:
            return {
                "success": False,
                "status": "INCOMPLETE_INPUT",
                "recommendedAction": "Professional Bodyshop Assessment",
                "reason": "Insufficient damage characteristics provided. Visual surveyor inspection required.",
                "isEligible": True,
                "isFallback": True,
            }

        d_norm = normalize_damage_type(damage_type)
        s_norm = normalize_severity(severity)
        p_norm = normalize_part(part)
        v_norm = normalize_vehicle_category(vehicle_category)

        state_idx = encode_state(d_norm, s_norm, p_norm, v_norm)
        state_key = get_state_key(d_norm, s_norm, p_norm, v_norm)

        # 1. Fetch eligible actions based on safety rules
        eligible_actions = get_eligible_actions(d_norm, s_norm, p_norm, v_norm)

        # 2. Get Q-values from policy
        all_q_values = self.agent.get_q_values(state_idx)

        # 3. Choose best action among ELIGIBLE actions
        best_action_id = self.agent.choose_action(
            state_idx,
            explore=False,
            eligible_actions_only=True,
            eligible_action_ids=eligible_actions,
        )

        best_meta = ACTION_METADATA[best_action_id]

        # 4. Calculate realistic cost & duration
        seg_mult = segment_multiplier if segment_multiplier is not None else (
            1.0 if v_norm == "hatchback" else (1.2 if v_norm == "sedan" else 1.45)
        )
        base_price = part_baseline_price if part_baseline_price is not None else 6500.0

        sev_factor = 1.0 if s_norm == "minor" else (1.4 if s_norm == "moderate" else 2.2)
        est_cost = round(base_price * best_meta["cost_multiplier"] * seg_mult * sev_factor)

        dur_min, dur_max = best_meta["typical_duration_hours"]
        est_duration_hours = round((dur_min + dur_max) / 2.0, 1)

        # Format duration string
        if est_duration_hours < 8:
            duration_str = f"{est_duration_hours:.1f} Hours (Same Day Delivery)"
        elif est_duration_hours <= 24:
            duration_str = f"{est_duration_hours:.0f} Hours (1 - 2 Business Days)"
        else:
            days = round(est_duration_hours / 8.0)
            duration_str = f"{est_duration_hours:.0f} Hours ({days} - {days+1} Business Days)"

        # 5. Generate engineering justification and concise user reason
        justification = self._generate_justification(
            d_norm, s_norm, p_norm, v_norm, best_action_id, best_meta
        )
        short_reason = self._generate_short_reason(
            d_norm, s_norm, p_norm, best_action_id
        )
        strategy_name = best_meta.get("simplified_name", best_meta["name"])
        repair_or_replace = best_meta.get("repair_or_replace", "Repair")

        # 6. Build alternative eligible actions
        alternatives = []
        for a_id in eligible_actions:
            if a_id == best_action_id:
                continue
            alt_meta = ACTION_METADATA[a_id]
            alt_cost = round(base_price * alt_meta["cost_multiplier"] * seg_mult * sev_factor)
            alt_dur = round((alt_meta["typical_duration_hours"][0] + alt_meta["typical_duration_hours"][1]) / 2.0, 1)
            alternatives.append({
                "actionId": a_id,
                "name": alt_meta["name"],
                "category": alt_meta["category"],
                "estimatedCost": alt_cost,
                "estimatedDurationHours": alt_dur,
                "qValue": all_q_values[a_id],
                "description": alt_meta["description"],
                "safetyLevel": alt_meta["safety_level"],
            })

        # Sort alternatives by Q-value descending
        alternatives.sort(key=lambda x: x["qValue"], reverse=True)

        return {
            "success": True,
            "status": "OPTIMAL_RECOMMENDATION",
            "strategyName": strategy_name,
            "shortReason": short_reason,
            "reason": short_reason,
            "repairOrReplacement": repair_or_replace,
            "state": {
                "damageType": d_norm,
                "severity": s_norm,
                "part": p_norm,
                "vehicleCategory": v_norm,
                "stateIndex": state_idx,
                "stateKey": state_key,
            },
            "recommendation": {
                "actionId": best_action_id,
                "strategyName": strategy_name,
                "shortReason": short_reason,
                "reason": short_reason,
                "repairOrReplacement": repair_or_replace,
                "actionName": best_meta["name"],
                "actionCode": best_meta["code"],
                "category": best_meta["category"],
                "description": best_meta["description"],
                "estimatedCost": est_cost,
                "estimatedCostRange": [round(est_cost * 0.85), round(est_cost * 1.15)],
                "estimatedDurationHours": est_duration_hours,
                "estimatedDurationFormatted": duration_str,
                "safetyLevel": best_meta["safety_level"],
                "preservesOemPaint": best_meta["preserves_oem_paint"],
                "justification": justification,
                "qValue": all_q_values[best_action_id],
            },
            "qValues": {
                ACTION_METADATA[i]["name"]: all_q_values[i] for i in range(len(ACTIONS))
            },
            "eligibleActions": [ACTION_METADATA[a]["name"] for a in eligible_actions],
            "alternatives": alternatives,
            "isSimulated": True,
            "simulationDisclaimer": "RL policy trained in simulated repair environment calibrated on OEM rate cards and body repair standards.",
        }

    def _generate_short_reason(
        self,
        dtype: str,
        sev: str,
        part: str,
        action_id: int,
    ) -> str:
        """Constructs a concise, professional reason based on Q-learning model output."""
        part_clean = part.replace("_", " ").strip()
        sev_clean = sev.lower().strip()
        dtype_clean = dtype.lower().strip()

        if action_id == 0:  # PDR
            return f"Suitable for the detected {sev_clean} {dtype_clean}. Paintless repair restores the panel without repainting."
        elif action_id == 1:  # Scratch Removal
            return f"Suitable for the detected {sev_clean} {dtype_clean} on the {part_clean}. Surface polishing and clearcoat blending restore the finish."
        elif action_id == 2:  # Panel Repair
            return f"Recommended for the {sev_clean} {dtype_clean} on the {part_clean}. Panel reshaping restores the contour without full part replacement."
        elif action_id == 3:  # Repainting
            return f"Recommended for the {sev_clean} {dtype_clean} on the {part_clean}. Computerized basecoat and clearcoat refinishing restore paint depth."
        elif action_id == 4:  # Component Replacement
            return f"Recommended for the {sev_clean} {dtype_clean} on the {part_clean}. Component replacement is required due to severe material deformation."
        elif action_id == 5:  # Professional Inspection
            return f"Recommended professional inspection for the {sev_clean} damage on the {part_clean} to verify structural integrity and sensor calibration."
        return f"Suitable for the detected {sev_clean} {dtype_clean} on the {part_clean}."

    def _generate_justification(
        self,
        dtype: str,
        sev: str,
        part: str,
        vcat: str,
        action_id: int,
        meta: Dict[str, Any],
    ) -> str:
        """Constructs automotive engineering rationale for the recommended strategy."""
        if action_id == 0:  # PDR
            return (
                f"Paintless Dent Repair (PDR) is recommended as the optimal non-invasive strategy. "
                f"Because the damage on the {part} is a {sev} dent without paint breach, PDR preserves "
                f"the factory OEM clearcoat, avoids color mismatches, minimizes vehicle downtime "
                f"to under 4 hours, and saves up to 60% compared to conventional body filler work."
            )
        elif action_id == 1:  # Scratch Removal
            return (
                f"Scratch Removal is selected as the direct target solution. "
                f"The surface abrasions on the {part} are cosmetic clearcoat defects. "
                f"Multi-stage machine compounding and panel blend will restore optical finish "
                f"without requiring unnecessary structural panel teardown."
            )
        elif action_id == 2:  # Panel Repair
            return (
                f"Conventional Panel Repair is selected because the {sev} {dtype} on the {part} involves "
                f"moderate metal stretching that exceeds cold-repair PDR tolerances, but does not compromise the "
                f"structural integrity of the vehicle. Stud pulling, contour leveling, and refinishing "
                f"will restore the OEM profile without incurring the cost of full part replacement."
            )
        elif action_id == 3:  # Repainting
            return (
                f"Professional Repainting is selected because the {sev} {dtype} on the {part} has breached "
                f"the protective clearcoat or color layer. Complete booth refinishing with primer, basecoat, "
                f"and UV clearcoat bake guarantees lasting corrosion resistance and factory color match."
            )
        elif action_id == 4:  # Component Replacement
            return (
                f"Component Replacement is indicated because the {sev} {dtype} on the {part} has compromised "
                f"the material structure beyond safe labor restoration limits. Attempting filler repairs on this "
                f"severity would result in long-term micro-cracking and diminished crash safety."
            )
        elif action_id == 5:  # Professional Inspection
            return (
                f"Safety Escalation & Diagnostic Inspection is MANDATORY. Because this involves {sev} impact "
                f"on the {part}, hidden crumple zone deformation, chassis misalignment, or ADAS radar sensor "
                f"displacement may have occurred. Comprehensive 3D laser measurement must precede cosmetic repair."
            )
        return meta["description"]
