from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Categorical

from lunar_rl.agents.ppo import (
    PPOConfig,
    clipped_policy_loss,
    explained_variance,
    mlp,
)


LSTMState = tuple[torch.Tensor, torch.Tensor]


class RecurrentActorCritic(nn.Module):
    def __init__(
        self,
        obs_dim: int = 8,
        n_actions: int = 4,
        hidden_size: int = 32,
    ):
        super().__init__()

        self.lstm = nn.LSTM(obs_dim, hidden_size)

        for name, param in self.lstm.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(param)
            else:
                nn.init.zeros_(param)

        self.actor = mlp(
            hidden_size, [64], n_actions, out_gain=0.01
        )

        self.critic = mlp(
            hidden_size, [64], 1, out_gain=1.0
        )

    def initial_state(self, batch_size: int) -> LSTMState:
        """Create empty hidden and cell states."""

        shape = (1, batch_size, self.lstm.hidden_size)
        weight = self.lstm.weight_ih_l0

        return weight.new_zeros(shape), weight.new_zeros(shape)

    @staticmethod
    def reset_state(
        state: LSTMState,
        done: torch.Tensor,
    ) -> LSTMState:
        """Clear memory for environments that just ended an episode."""

        h, c = state

        mask = done.bool().view(1, -1, 1)

        return (
            h.masked_fill(mask, 0.0),
            c.masked_fill(mask, 0.0),
        )

    def forward(
        self,
        obs: torch.Tensor,
        state: LSTMState,
    ) -> tuple[Categorical, torch.Tensor, LSTMState]:
        """Process sequences without internal episode boundaries."""

        features, next_state = self.lstm(obs, state)

        dist = Categorical(logits=self.actor(features))
        values = self.critic(features).squeeze(-1)

        return dist, values, next_state

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        state: LSTMState,
        dones: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate ordered sequences. dones[t] marks the end of step t."""

        boundaries = dones[:-1].bool().any(dim=1)
        stops = (boundaries.nonzero(as_tuple=True)[0] + 1).tolist()

        features = []
        start = 0

        for stop in stops:
            output, state = self.lstm(obs[start:stop], state)
            features.append(output)

            state = self.reset_state(state, dones[stop - 1])
            start = stop

        output, _ = self.lstm(obs[start:], state)
        features.append(output)

        hidden = torch.cat(features, dim=0)

        dist = Categorical(logits=self.actor(hidden))
        values = self.critic(hidden).squeeze(-1)

        return dist.log_prob(actions), dist.entropy(), values

class RecurrentRollout(NamedTuple):
    """Time-major tensors. h and c are saved before processing obs[t]."""

    obs: torch.Tensor
    actions: torch.Tensor
    logprobs: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    values: torch.Tensor
    dones: torch.Tensor
    h: torch.Tensor
    c: torch.Tensor

    @property
    def initial_state(self) -> LSTMState:
        return self.h[:1], self.c[:1]

    def minibatches(
        self,
        batch_size: int,
        sequence_length: int,
        rng: np.random.Generator,
    ):
        steps, n_envs = self.obs.shape[:2]

        if sequence_length <= 0 or steps % sequence_length:
            raise ValueError(
                "sequence_length must divide the rollout length"
            )

        if batch_size <= 0 or batch_size % sequence_length:
            raise ValueError(
                "batch_size must be a multiple of sequence_length"
            )

        count = (steps // sequence_length) * n_envs
        per_batch = batch_size // sequence_length

        device = self.obs.device

        order = torch.as_tensor(
            rng.permutation(count), device=device
        )

        offsets = torch.arange(
            sequence_length, device=device
        )[:, None]

        for ids in order.split(per_batch):
            envs = ids % n_envs
            starts = (ids // n_envs) * sequence_length
            times = starts + offsets

            yield RecurrentRollout(
                *(x[times, envs] for x in self)
            )

@dataclass
class RecurrentPPOConfig(PPOConfig):
    lstm_size: int = 32
    sequence_length: int = 16

class RecurrentPPOAgent:
    def __init__(
        self,
        obs_dim: int = 8,
        n_actions: int = 4,
        cfg: RecurrentPPOConfig | None = None,
        seed: int = 0,
        device: str = "cpu",
    ):
        self.cfg = cfg or RecurrentPPOConfig()
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)

        self.policy = RecurrentActorCritic(
            obs_dim, n_actions, self.cfg.lstm_size
        ).to(self.device)

        self.optimizer = torch.optim.Adam(
            self.policy.parameters(),
            lr=self.cfg.learning_rate,
            eps=self.cfg.adam_eps,
        )
        self.reset_memory()

    def update(self, rollout: RecurrentRollout) -> dict[str, float]:
        cfg = self.cfg
        history = {}

        for _ in range(cfg.n_epochs):
            batches = rollout.minibatches(
                cfg.batch_size, cfg.sequence_length, self.rng
            )

            for batch in batches:
                adv = batch.advantages

                if cfg.normalize_advantage and adv.numel() > 1:
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                logp, entropy, values = self.policy.evaluate_actions(
                    batch.obs,
                    batch.actions,
                    batch.initial_state,
                    batch.dones,
                )

                pg_loss, stats = clipped_policy_loss(
                    logp,
                    batch.logprobs,
                    adv,
                    cfg.clip_range,
                )

                value_loss = F.mse_loss(values, batch.returns)

                loss = (
                    pg_loss
                    + cfg.vf_coef * value_loss
                    - cfg.ent_coef * entropy.mean()
                )

                self.optimizer.zero_grad(set_to_none=True)

                loss.backward()

                nn.utils.clip_grad_norm_(
                    self.policy.parameters(),
                    cfg.max_grad_norm,
                )

                self.optimizer.step()

                stats.update(
                    policy_loss=pg_loss.item(),
                    value_loss=value_loss.item(),
                    entropy=entropy.mean().item(),
                )

                for key, value in stats.items():
                    history.setdefault(key, []).append(value)

        out = {k: float(np.mean(v)) for k, v in history.items()}

        out["explained_variance"] = explained_variance(
            rollout.values.cpu().numpy(),
            rollout.returns.cpu().numpy(),
        )

        return out

    def reset_memory(self) -> None:
        """Clear LSTM memory before a new evaluation episode."""
        self._eval_state = self.policy.initial_state(1)

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = True) -> int:
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        dist, _, self._eval_state = self.policy(
            x.view(1, 1, self.obs_dim), self._eval_state
        )
        action = dist.probs.argmax(dim=-1) if deterministic else dist.sample()
        return int(action.item())

    def save(self, path: str | Path) -> None:
        """Save the policy and configuration without episode-specific memory."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "policy": self.policy.state_dict(),
            "config": asdict(self.cfg),
            "obs_dim": self.obs_dim,
            "n_actions": self.n_actions,
        }, path)

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> RecurrentPPOAgent:
        ckpt = torch.load(path, map_location=device, weights_only=True)
        agent = cls(
            obs_dim=ckpt["obs_dim"],
            n_actions=ckpt["n_actions"],
            cfg=RecurrentPPOConfig(**ckpt["config"]),
            device=device,
        )
        agent.policy.load_state_dict(ckpt["policy"])
        agent.policy.eval()
        return agent
