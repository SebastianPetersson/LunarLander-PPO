"""Environment factory for LunarLander-v3.

Seeding in Gymnasium works through ``env.reset(seed=...)``: passing a seed
re-initialises the environment's internal RNG (terrain shape, initial push,
wind phase), and subsequent ``reset()`` calls without a seed continue that
same RNG stream. ``make_env`` therefore performs the first seeded reset for
you, and evaluation code resets every episode with an explicit seed so each
episode is individually reproducible.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

ENV_ID = "LunarLander-v3"


def stack_observations(
    env: gym.Env,
    size: int,
    *,
    transition_history: bool = False,
) -> gym.Env:
    """Apply transition history or observation stacking."""

    if transition_history:
        if size != 1:
            raise ValueError("transition_history requires frame_stack=1")

        return TransitionHistory(env)

    if size == 1:
        return env

    stacked = gym.wrappers.FrameStackObservation(
        env,
        stack_size=size,
        padding_type="reset",
    )

    return gym.wrappers.FlattenObservation(stacked)


def stack_for_agent(env: gym.Env, agent) -> gym.Env:
    """Apply the observation history expected by the agent."""

    cfg = getattr(agent, "cfg", None)

    return stack_observations(
        env,
        getattr(cfg, "frame_stack", 1),
        transition_history=getattr(cfg, "transition_history", False),
    )


class TransitionHistory(gym.Wrapper):
    """Provide the previous observation, the action taken, and the current observation."""

    def __init__(self, env: gym.Env):
        super().__init__(env)

        obs = env.observation_space
        n = env.action_space.n

        self._actions = np.eye(n, dtype=np.float32)
        self._no_action = np.zeros(n, dtype=np.float32)

        self.observation_space = gym.spaces.Box(
            low=np.concatenate((obs.low, self._no_action, obs.low)),
            high=np.concatenate((obs.high, np.ones(n, dtype=np.float32), obs.high)),
            dtype=np.float32,
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._previous = obs.copy()

        return np.concatenate((obs, self._no_action, obs)), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        history = np.concatenate(
            (self._previous, self._actions[action], obs)
        )

        self._previous = obs.copy()

        return history, reward, terminated, truncated, info


class MixedWind(gym.Wrapper):
    """Randomize wind conditions with adjustable difficulty."""

    def __init__(self, env: gym.Env):
        super().__init__(env)

        self._wind_rng = np.random.default_rng()

        self.wind_probability = 0.5
        self.wind_power = self.unwrapped.wind_power
        self.turbulence_power = self.unwrapped.turbulence_power

    def set_wind_stage(
        self,
        probability: float,
        wind_power: float,
        turbulence_power: float,
    ):
        """Configure wind difficulty for upcoming episodes."""

        self.wind_probability = probability
        self.wind_power = wind_power
        self.turbulence_power = turbulence_power

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ):
        if seed is not None:
            wind_seed = np.random.SeedSequence(seed).spawn(1)[0]
            self._wind_rng = np.random.default_rng(wind_seed)

        self.unwrapped.enable_wind = (
            self._wind_rng.random() < self.wind_probability
        )

        self.unwrapped.wind_power = self.wind_power
        self.unwrapped.turbulence_power = self.turbulence_power

        return super().reset(seed=seed, options=options)


class TouchdownPenalty(gym.Wrapper):
    """Charge extra for side thrust after sustained contact with both legs."""

    def __init__(self, env: gym.Env, penalty: float, contact_steps: int = 5):
        super().__init__(env)
        self.penalty = penalty
        self.contact_steps = contact_steps
        self._contact_streak = 0

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        self._contact_streak = 0
        return super().reset(seed=seed, options=options)

    def step(self, action):
        penalize = self._contact_streak >= self.contact_steps and action in (1, 3)
        obs, reward, terminated, truncated, info = super().step(action)

        if penalize:
            reward -= self.penalty

        if obs[6] > 0.5 and obs[7] > 0.5:
            self._contact_streak += 1
        else:
            self._contact_streak = 0

        return obs, reward, terminated, truncated, info


def make_env(
    seed: int | None = None,
    *,
    enable_wind: bool = False,
    wind_power: float = 15.0,
    turbulence_power: float = 1.5,
    render_mode: str | None = None,
) -> gym.Env:
    """Create a discrete-action LunarLander-v3 environment.

    Args:
        seed: If given, seeds the environment RNG (via a first ``reset``) and
            the action / observation spaces, so ``env.action_space.sample()``
            is reproducible too.
        enable_wind: Turn on the wind + turbulence model.
        wind_power: Max magnitude of the linear wind (Gymnasium accepts 0-20).
        turbulence_power: Max magnitude of rotational turbulence (0-2).
        render_mode: ``None`` for training, ``"rgb_array"`` for recording GIFs,
            ``"human"`` to watch live.

    Returns:
        The wrapped environment (with Gymnasium's default 1000-step TimeLimit).
    """
    env = gym.make(
        ENV_ID,
        continuous=False,
        enable_wind=enable_wind,
        wind_power=wind_power,
        turbulence_power=turbulence_power,
        render_mode=render_mode,
    )
    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)
        env.observation_space.seed(seed)
    return env


def env_condition_name(env_kwargs: dict[str, Any] | None) -> str:
    """Short, stable label for an environment configuration (used in result files)."""
    env_kwargs = env_kwargs or {}
    if not env_kwargs.get("enable_wind", False):
        return "no_wind"
    wind = env_kwargs.get("wind_power", 15.0)
    turb = env_kwargs.get("turbulence_power", 1.5)
    return f"wind{wind:g}_turb{turb:g}"
