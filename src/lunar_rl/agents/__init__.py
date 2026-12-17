"""Load either PPO policy for evaluation and recording."""

from pathlib import Path

from lunar_rl.agents.base import Agent
from lunar_rl.agents.ppo import PPOAgent
from lunar_rl.agents.recurrent_ppo import RecurrentPPOAgent

_AGENTS = {"ppo": PPOAgent, "recurrent_ppo": RecurrentPPOAgent}
AGENT_NAMES = tuple(_AGENTS)


def load_agent(name: str, model_path: str | Path) -> Agent:
    if name not in _AGENTS:
        raise ValueError(f"Unknown agent {name!r}. Choose from {AGENT_NAMES}.")
    return _AGENTS[name].load(model_path)


__all__ = ["AGENT_NAMES", "Agent", "load_agent"]
