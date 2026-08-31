"""Preventive-maintenance toy MDP.

Ported from bellman_flow_toylab/toylab/envs/maintenance.py (the bellman-flows-study
project's own toylab), unmodified apart from the gymnasium registration wrapper
below, to match this repo's existing toy-environment convention.

State = damage_level only. Actions: 0=operate, 1=maintain, 2=replace.
failure_penalty is made large and rare so mean-optimal and CVaR-optimal
policies differ by design -- this env exists specifically to test whether
risk-sensitive readouts (CVaR) matter, not just mean return.
"""
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Any, Dict, Optional, Tuple


class MaintenanceEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        D: int = 20,
        p_small: float = 0.5,
        p_large: float = 0.15,
        jump_size: int = 4,
        repair_amount: int = 8,
        p_shock: float = 0.05,
        shock_size: int = 6,
        operating_cost: float = 1.0,
        maintenance_cost: float = 5.0,
        replacement_cost: float = 10.0,
        failure_penalty: float = 50.0,
        max_episode_steps: int = 200,
    ):
        super().__init__()
        self.D = D
        self.p_small = p_small
        self.p_large = p_large
        self.jump_size = jump_size
        self.repair_amount = repair_amount
        self.p_shock = p_shock
        self.shock_size = shock_size
        self.operating_cost = operating_cost
        self.maintenance_cost = maintenance_cost
        self.replacement_cost = replacement_cost
        self.failure_penalty = failure_penalty
        self.max_episode_steps = max_episode_steps

        self.action_space = spaces.Discrete(3)  # 0=operate, 1=maintain, 2=replace
        self.observation_space = spaces.Discrete(D + 1)  # damage 0..D

        self.damage = None
        self._t = 0

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[int, Dict[str, Any]]:
        super().reset(seed=seed)
        if options and "start_damage" in options:
            self.damage = int(options["start_damage"])
        else:
            self.damage = int(self.np_random.integers(0, self.D))
        self._t = 0
        return self.damage, {"damage": self.damage}

    def step(self, action: int) -> Tuple[int, float, bool, bool, Dict[str, Any]]:
        failure = False
        if action == 0:  # operate
            self.damage += int(self.np_random.random() < self.p_small)
            self.damage += self.jump_size * int(self.np_random.random() < self.p_large)
            reward = -self.operating_cost
        elif action == 1:  # maintain
            self.damage = max(0, self.damage - self.repair_amount)
            reward = -self.maintenance_cost
        else:  # replace
            self.damage = 0
            reward = -self.replacement_cost

        if self.np_random.random() < self.p_shock:
            self.damage += self.shock_size

        if self.damage >= self.D:
            failure = True
            reward -= self.failure_penalty
            self.damage = self.D  # clamp, terminal

        self.damage = int(np.clip(self.damage, 0, self.D))
        self._t += 1
        terminated = bool(failure)
        truncated = self._t >= self.max_episode_steps
        return self.damage, float(reward), terminated, truncated, {"damage": self.damage, "failure": failure}

    def threshold_policy(self, T: int):
        """Behavior policy: operate until damage >= T, then maintain (favored
        over replace, cheaper) -- gives meaningful offline support without
        perfect optimality."""
        def policy(damage):
            return 0 if damage < T else 1
        return policy

    def get_theoretical_properties(self):
        return None  # no closed form -- exact ground truth would need DP over (D+1) states; not implemented here, use large-N MC.


def register_maintenance_env():
    """Register the environment with gymnasium."""
    try:
        gym.register(
            id='Maintenance-v0',
            entry_point='maintenance_env:MaintenanceEnv',
            max_episode_steps=200,
        )
    except gym.error.Error:
        pass  # Already registered
