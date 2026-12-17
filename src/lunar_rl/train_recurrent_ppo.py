"""Train recurrent PPO with time-ordered rollouts and periodic validation."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import closing
from math import ceil
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from gymnasium.vector import SyncVectorEnv
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from lunar_rl.agents.ppo import compute_gae
from lunar_rl.agents.recurrent_ppo import (
    LSTMState,
    RecurrentPPOAgent,
    RecurrentPPOConfig,
    RecurrentRollout,
)
from lunar_rl.train_ppo import bootstrap_truncations, get_wind_stage, make_vec_env
from lunar_rl.utils import save_config, set_global_seed
from lunar_rl.validation import PeriodicValidator


@torch.no_grad()
def recurrent_values(
    agent: RecurrentPPOAgent,
    obs: np.ndarray,
    state: LSTMState,
) -> np.ndarray:
    """Estimate values without advancing the stored training state."""

    x = torch.as_tensor(
        obs,
        dtype=torch.float32,
        device=agent.device,
    )

    _, values, _ = agent.policy(x.unsqueeze(0), state)

    return values.squeeze(0).cpu().numpy()


def finish_step(
    agent: RecurrentPPOAgent,
    rewards: np.ndarray,
    terminated: np.ndarray,
    truncated: np.ndarray,
    info: dict,
    next_state: LSTMState,
) -> tuple[np.ndarray, np.ndarray, LSTMState]:
    """Bootstrap timeouts before clearing memory for completed episodes."""

    def timeout_values(final_obs: np.ndarray) -> np.ndarray:
        mask = torch.as_tensor(
            truncated & ~terminated,
            device=agent.device,
        )

        h, c = next_state

        return recurrent_values(
            agent,
            final_obs,
            (h[:, mask], c[:, mask]),
        )

    adjusted = bootstrap_truncations(
        rewards,
        terminated,
        truncated,
        info.get("final_obs"),
        timeout_values,
        agent.cfg.gamma,
    )

    done = terminated | truncated

    done_t = torch.as_tensor(done, device=agent.device)

    state = agent.policy.reset_state(next_state, done_t)

    return adjusted, done, state


@torch.no_grad()
def collect_rollout(
    agent: RecurrentPPOAgent,
    envs: SyncVectorEnv,
    obs: np.ndarray,
    state: LSTMState,
    global_step: int,
    *,
    before_step: Callable[[int], None] | None = None,
    on_step: Callable[[int, np.ndarray, np.ndarray], None] | None = None,
) -> tuple[RecurrentRollout, np.ndarray, LSTMState]:
    """Collect one rollout and return the observation and memory for the next."""

    cfg = agent.cfg
    device = agent.device
    steps, n = cfg.n_steps, envs.num_envs

    # Allocate rollout storage
    observations = torch.empty(steps, n, agent.obs_dim, device=device)
    actions = torch.empty(steps, n, dtype=torch.long, device=device)
    logprobs = torch.empty(steps, n, device=device)
    values = torch.empty(steps, n, device=device)

    # Store LSTM memory before each observation
    h = torch.empty(steps, n, cfg.lstm_size, device=device)
    c = torch.empty_like(h)

    rewards = np.empty((steps, n), dtype=np.float32)
    dones = np.empty((steps, n), dtype=bool)

    for t in range(steps):

        # Store current observation and memory
        observations[t] = torch.as_tensor(obs, device=device)

        h[t] = state[0][0]
        c[t] = state[1][0]

        # Forward pass through the recurrent network
        dist, value, next_state = agent.policy(
            observations[t:t + 1], state
        )

        # Sample and store actions
        action = dist.sample()

        actions[t] = action[0]
        logprobs[t] = dist.log_prob(action)[0]
        values[t] = value[0]

        # Apply curriculum changes when necessary
        step = global_step + (t + 1) * n

        if before_step is not None:
            before_step(step)

        # Execute actions in all parallel environments
        obs, raw_rewards, terminated, truncated, info = envs.step(
            actions[t].cpu().numpy()
        )

        # Handle timeouts and reset completed environments' memory
        rewards[t], dones[t], state = finish_step(
            agent,
            raw_rewards,
            terminated,
            truncated,
            info,
            next_state,
        )

        # Track original episode rewards and lengths
        if on_step is not None:
            on_step(step, raw_rewards, dones[t])

    # Calculate Generalized Advantage Estimation
    advantages, returns = compute_gae(
        rewards,
        values.cpu().numpy(),
        dones,
        recurrent_values(agent, obs, state),
        cfg.gamma,
        cfg.gae_lambda,
    )

    # Build the recurrent rollout
    rollout = RecurrentRollout(
        obs=observations,
        actions=actions,
        logprobs=logprobs,
        advantages=torch.as_tensor(advantages, device=device),
        returns=torch.as_tensor(returns, device=device),
        values=values,
        dones=torch.as_tensor(dones, device=device),
        h=h,
        c=c,
    )

    return rollout, obs, state


def train_one(cfg: dict, seed: int, progress_bar: bool = True) -> dict:
    """Train one seed and save the best validation and final policies."""
    name = cfg["name"]
    train = cfg["train"]
    ev = cfg["eval"]
    ppo = RecurrentPPOConfig(**cfg["ppo"])

    n = int(train["n_envs"])
    batch = n * ppo.n_steps
    updates = ceil(int(train["total_timesteps"]) / batch)
    total = updates * batch
    mixed = train.get("mixed_wind", False)
    curriculum = train.get("curriculum", False)
    stage = int(train.get("stage_steps", 393_216))
    probability = float(train.get("final_wind_probability", 0.5))

    if ppo.sequence_length <= 0 or ppo.n_steps % ppo.sequence_length or ppo.batch_size % ppo.sequence_length:
        raise ValueError("sequence_length must divide both n_steps and batch_size")
    if curriculum and (not mixed or stage <= 0 or stage % batch):
        raise ValueError("Curriculum needs mixed wind and rollout-aligned stages")
    if not 0 <= probability <= 1:
        raise ValueError("Invalid final wind probability")
    if train.get("lr_decay", False):
        raise ValueError("This recurrent trainer uses a fixed learning rate")

    torch.set_num_threads(train.get("torch_threads", 1))
    set_global_seed(seed)

    tag = f"seed_{seed}"
    models = Path("models") / name / tag
    curves = Path("results/curves") / name
    logs = Path("runs") / name / tag
    save_config({**cfg, "seed": seed}, models / "config.yaml")
    save_config(cfg, curves / "config.yaml")

    envs = make_vec_env(
        n, cfg["env"], mixed_wind=mixed,
        frame_stack=ppo.frame_stack,
        transition_history=ppo.transition_history,
        touchdown_penalty=train.get("touchdown_penalty", 0.0),
    )

    with closing(envs), SummaryWriter(str(logs)) as writer:
        agent = RecurrentPPOAgent(
            obs_dim=int(envs.single_observation_space.shape[0]),
            n_actions=int(envs.single_action_space.n),
            cfg=ppo, seed=seed, device=train.get("device", "cpu"),
        )

        validator = PeriodicValidator(
            eval_freq=ev["freq"],
            n_episodes=ev["n_episodes"],
            seed_start=ev["seed_start"],
            env_kwargs=cfg["env"],
            conditions=ev.get("conditions"),
            curve_path=curves / f"{tag}.csv",
            save_best=lambda: agent.save(models / "best_model.pt"),
            tag=f"[seed {seed}]",
        )

        def validate(step: int) -> None:
            for key, value in validator.validate(agent, step).items():
                if key != "n_episodes":
                    writer.add_scalar(f"eval/{key}", value, step)

        def set_stage(step: int) -> None:
            if curriculum and step in (0, stage, 2 * stage, 3 * stage):
                wind = get_wind_stage(step, stage, probability)
                envs.call("set_wind_stage", *wind)
                writer.add_scalar("train/wind_probability", wind[0], step)

        ep_returns = np.zeros(n)
        ep_lengths = np.zeros(n, dtype=np.int64)

        def log_episodes(step: int, rewards: np.ndarray, dones: np.ndarray) -> None:
            ep_returns[:] += rewards
            ep_lengths[:] += 1
            for i in np.flatnonzero(dones):
                writer.add_scalar("train/episode_return", ep_returns[i], step)
                writer.add_scalar("train/episode_length", ep_lengths[i], step)
            ep_returns[dones] = 0
            ep_lengths[dones] = 0

        start = perf_counter()
        validator.start()
        validate(0)
        set_stage(0)
        obs, _ = envs.reset(seed=[seed + i for i in range(n)])
        # Training memory persists across rollouts and is independent of validation.
        state = agent.policy.initial_state(n)

        for update in tqdm(range(updates), disable=not progress_bar):
            rollout, obs, state = collect_rollout(
                agent, envs, obs, state, update * batch,
                before_step=set_stage, on_step=log_episodes,
            )
            stats = agent.update(rollout)
            step = (update + 1) * batch
            stats["learning_rate"] = agent.optimizer.param_groups[0]["lr"]
            for key, value in stats.items():
                writer.add_scalar(f"train/{key}", value, step)
            writer.add_scalar("time/steps_per_s", step / (perf_counter() - start), step)

            if validator.due(step) or step == total:
                validate(step)

        agent.save(models / "final_model.pt")

    elapsed = perf_counter() - start
    return {
        "seed": seed,
        "minutes": elapsed / 60,
        "fps": total / elapsed,
        "best_val_return": validator.best_mean,
    }
