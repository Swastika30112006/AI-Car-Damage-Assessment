"""
Simulated Vehicle Repair Environment (MDP) for Reinforcement Learning.

Provides an independent simulated workshop environment where the RL agent:
- Observes vehicle damage states (type, severity, part, vehicle category).
- Executes proposed repair actions.
- Receives simulated costs, durations, and multi-objective rewards.
- Transitions to a terminal repaired state.

ASSUMPTIONS (Clearly Documented for Academic & Audit Rigor):
1. Simulated costs reflect empirical Indian metropolitan automotive body shop labor rates (₹600 - 850/hr).
2. Segment multipliers: Hatchback = 1.0x, Sedan = 1.2x, SUV = 1.45x.
3. Repair durations reflect typical real-world turnaround from intake to final quality check.
4. Outcome quality scores represent expert engineer quality audits post-repair (0.0 to 1.0).
"""

import random
from typing import Any, Dict, Optional, Tuple

from backend.rl_module.action_space import (
    ACTION_METADATA,
    ACTIONS,
    is_action_eligible,
)
from backend.rl_module.reward_function import compute_reward
from backend.rl_module.state_space import (
    DAMAGE_TYPES,
    PART_CATEGORIES,
    SEVERITY_LEVELS,
    TOTAL_STATES,
    VEHICLE_CATEGORIES,
    decode_state,
    encode_state,
    get_state_key,
)


class VehicleRepairEnvironment:
    """
    Finite Markov Decision Process environment for intelligent vehicle repair recommendation.
    """

    def __init__(self, seed: Optional[int] = 42):
        if seed is not None:
            random.seed(seed)
        self.current_state_idx: int = 0
        self.current_state_tuple: Tuple[str, str, str, str] = ("dent", "minor", "door", "sedan")
        self.step_count: int = 0
        self.reset()

    def reset(self, specific_state: Optional[Tuple[str, str, str, str]] = None) -> int:
        """
        Resets environment to a new damage scenario.
        If specific_state is provided (dtype, sev, part, vcat), uses it; otherwise picks randomly.
        """
        if specific_state:
            dtype, sev, part, vcat = specific_state
            self.current_state_idx = encode_state(dtype, sev, part, vcat)
            self.current_state_tuple = (dtype, sev, part, vcat)
        else:
            self.current_state_idx = random.randint(0, TOTAL_STATES - 1)
            self.current_state_tuple = decode_state(self.current_state_idx)

        self.step_count = 0
        return self.current_state_idx

    def simulate_repair_metrics(
        self,
        damage_type: str,
        severity: str,
        part: str,
        vehicle_category: str,
        action_id: int,
    ) -> Tuple[float, float, float]:
        """
        Simulates realistic repair cost, turnaround hours, and outcome quality.
        Returns (cost_inr, duration_hours, outcome_quality).
        """
        meta = ACTION_METADATA.get(action_id, ACTION_METADATA[0])
        cost_mult = meta["cost_multiplier"]
        dur_min, dur_max = meta["typical_duration_hours"]

        # Category multiplier
        cat_mult = 1.0
        if vehicle_category == "sedan":
            cat_mult = 1.20
        elif vehicle_category == "suv":
            cat_mult = 1.45

        # Base part pricing
        part_base_price = 6000.0
        if part in ["hood", "bonnet"]:
            part_base_price = 8500.0
        elif part in ["door"]:
            part_base_price = 7200.0
        elif part in ["bumper"]:
            part_base_price = 5500.0
        elif part in ["structural"]:
            part_base_price = 18000.0

        # Severity multiplier
        sev_mult = 1.0
        if severity == "moderate":
            sev_mult = 1.40
        elif severity == "severe":
            sev_mult = 2.20

        simulated_cost = round(part_base_price * cost_mult * cat_mult * sev_mult, 2)
        simulated_duration = round(random.uniform(dur_min, dur_max) * (1.1 if vehicle_category == "suv" else 1.0), 1)

        # Outcome quality based on action eligibility and suitability
        is_ok, _ = is_action_eligible(damage_type, severity, part, vehicle_category, action_id)
        if is_ok:
            outcome_quality = round(random.uniform(0.88, 0.98), 3)
        else:
            outcome_quality = round(random.uniform(0.20, 0.45), 3)

        return simulated_cost, simulated_duration, outcome_quality

    def step(self, action_id: int) -> Tuple[int, float, bool, Dict[str, Any]]:
        """
        Executes action in the simulated repair environment.
        Returns (next_state_idx, reward, done, info).
        """
        dtype, sev, part, vcat = self.current_state_tuple

        cost, duration, quality = self.simulate_repair_metrics(
            dtype, sev, part, vcat, action_id
        )

        reward, breakdown = compute_reward(
            damage_type=dtype,
            severity=sev,
            part=part,
            vehicle_category=vcat,
            action_id=action_id,
            simulated_cost=cost,
            simulated_duration=duration,
            outcome_quality=quality,
        )

        self.step_count += 1
        done = True  # Single-incident decision episode terminates after action execution

        info = {
            "state_key": get_state_key(dtype, sev, part, vcat),
            "state_tuple": self.current_state_tuple,
            "action_id": action_id,
            "action_name": ACTION_METADATA[action_id]["name"],
            "simulated_cost_inr": cost,
            "simulated_duration_hours": duration,
            "outcome_quality": quality,
            "breakdown": breakdown,
            "is_simulated": True,
        }

        # Terminal state index = current_state_idx (or 0 for terminal)
        next_state_idx = self.current_state_idx

        return next_state_idx, reward, done, info
