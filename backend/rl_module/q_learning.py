"""
Tabular Q-Learning Implementation for Intelligent Vehicle Repair Recommendation.

Implements the standard temporal-difference Q-Learning algorithm:
Q(s,a) <- Q(s,a) + alpha * [ r + gamma * max_a' Q(s',a') - Q(s,a) ]

Configurable Hyperparameters:
- learning_rate (alpha): 0.1 (Step size for updating estimates)
- discount_factor (gamma): 0.95 (Weighs current vs future expected rewards)
- initial_epsilon: 1.0 (Initial exploration probability)
- min_epsilon: 0.01 (Exploration floor to retain minor adaptability)
- epsilon_decay: 0.995 (Multiplicative decay factor per episode)
"""

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from backend.rl_module.action_space import ACTIONS
from backend.rl_module.state_space import TOTAL_STATES


class QLearningAgent:
    def __init__(
        self,
        num_states: int = TOTAL_STATES,
        num_actions: int = len(ACTIONS),
        learning_rate: float = 0.1,
        discount_factor: float = 0.95,
        initial_epsilon: float = 1.0,
        min_epsilon: float = 0.01,
        epsilon_decay: float = 0.995,
    ):
        self.num_states = num_states
        self.num_actions = num_actions
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = initial_epsilon
        self.initial_epsilon = initial_epsilon
        self.min_epsilon = min_epsilon
        self.epsilon_decay = epsilon_decay

        # Initialize Q-table to zeros: shape (270, 5)
        self.q_table: np.ndarray = np.zeros((num_states, num_actions), dtype=np.float64)

        # Training history logs
        self.training_episodes: int = 0
        self.episode_rewards: List[float] = []
        self.epsilon_history: List[float] = []
        self.td_errors: List[float] = []

    def choose_action(
        self,
        state_idx: int,
        explore: bool = True,
        eligible_actions_only: bool = False,
        eligible_action_ids: Optional[List[int]] = None,
    ) -> int:
        """
        Selects action using epsilon-greedy strategy.
        If explore=False, selects greedily: argmax_a Q(s, a).
        If eligible_actions_only=True, restricts selection to eligible actions.
        """
        valid_actions = eligible_action_ids if (eligible_actions_only and eligible_action_ids) else ACTIONS

        if explore and random.random() < self.epsilon:
            # Exploration: pick randomly among valid actions
            return random.choice(valid_actions)
        else:
            # Exploitation: pick action with maximum Q-value
            q_values = self.q_table[state_idx]
            if eligible_actions_only and eligible_action_ids:
                # Mask ineligible actions with -infinity
                masked_q = np.full_like(q_values, -1e9)
                for a in eligible_action_ids:
                    masked_q[a] = q_values[a]
                best_action = int(np.argmax(masked_q))
            else:
                best_action = int(np.argmax(q_values))
            return best_action

    def update(
        self,
        state_idx: int,
        action_idx: int,
        reward: float,
        next_state_idx: int,
        done: bool,
    ) -> float:
        """
        Standard Bellman Temporal Difference update:
        TD Target = r + gamma * max_a' Q(s', a') if not done else r
        TD Error = TD Target - Q(s, a)
        Q(s, a) = Q(s, a) + alpha * TD Error
        """
        current_q = self.q_table[state_idx, action_idx]

        if done:
            target = reward
        else:
            max_future_q = np.max(self.q_table[next_state_idx])
            target = reward + self.discount_factor * max_future_q

        td_error = target - current_q
        self.q_table[state_idx, action_idx] += self.learning_rate * td_error

        return float(abs(td_error))

    def decay_epsilon(self):
        """Gradually decays exploration rate toward min_epsilon."""
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

    def get_q_values(self, state_idx: int) -> List[float]:
        """Returns Q-values for all 5 actions in a given state."""
        return [round(float(q), 3) for q in self.q_table[state_idx]]

    def save(self, filepath: Path):
        """Serializes Q-table and metadata to JSON."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "algorithm": "Tabular Q-Learning",
            "num_states": self.num_states,
            "num_actions": self.num_actions,
            "hyperparameters": {
                "learning_rate": self.learning_rate,
                "discount_factor": self.discount_factor,
                "initial_epsilon": self.initial_epsilon,
                "min_epsilon": self.min_epsilon,
                "epsilon_decay": self.epsilon_decay,
            },
            "training_episodes": self.training_episodes,
            "current_epsilon": round(self.epsilon, 4),
            "q_table": self.q_table.tolist(),
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def load(self, filepath: Path) -> bool:
        """Loads serialized Q-table from JSON."""
        filepath = Path(filepath)
        if not filepath.exists():
            return False

        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)

            self.num_states = data.get("num_states", self.num_states)
            self.num_actions = data.get("num_actions", self.num_actions)
            params = data.get("hyperparameters", {})
            self.learning_rate = params.get("learning_rate", self.learning_rate)
            self.discount_factor = params.get("discount_factor", self.discount_factor)
            self.training_episodes = data.get("training_episodes", 0)
            self.epsilon = data.get("current_epsilon", self.min_epsilon)

            q_list = data.get("q_table", [])
            self.q_table = np.array(q_list, dtype=np.float64)
            return True
        except Exception as e:
            print(f"Error loading Q-table from {filepath}: {e}")
            return False
