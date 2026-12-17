import pytest

from lunar_rl.agents import AGENT_NAMES, Agent, load_agent
from lunar_rl.agents.ppo import PPOAgent
from lunar_rl.agents.recurrent_ppo import RecurrentPPOAgent
from lunar_rl.train import TRAINERS


def test_all_trainers_have_loaders():
    assert set(AGENT_NAMES) == set(TRAINERS)


@pytest.mark.parametrize("name, policy", [("ppo", PPOAgent), ("recurrent_ppo", RecurrentPPOAgent)])
def test_load_policy(name, policy, tmp_path):
    path = tmp_path / "policy.pt"
    policy().save(path)
    agent = load_agent(name, path)
    assert isinstance(agent, policy)
    assert isinstance(agent, Agent)


def test_unknown_agent_raises():
    with pytest.raises(ValueError, match="Unknown agent"):
        load_agent("unknown", "unused.pt")
