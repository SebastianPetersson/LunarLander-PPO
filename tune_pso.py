"""Run from lunar-wind-v2. Without --screen this is a small wiring test."""

import argparse
import csv
from copy import deepcopy
from math import isfinite, log
from pathlib import Path
from statistics import fmean
from uuid import uuid4

import torch
from torchswarm.particle import Particle

from lunar_rl.train import train_seed
from lunar_rl.utils import load_config, save_config

OLD_BASE = "results/curves/tune_ppo_moderate_lr_1e-3/config.yaml"
MIN_LR, MAX_LR, MAX_ENTROPY = 0.0003, 0.002, 0.02
BASELINE = (0.001, 0.01)


def decode(position):
    x, y = position.flatten().tolist()
    return MIN_LR * (MAX_LR / MIN_LR) ** x, MAX_ENTROPY * y


def configured(base, name, settings):
    cfg = deepcopy(base)
    cfg["name"] = name
    cfg["ppo"].update(learning_rate=settings[0], ent_coef=settings[1])
    return cfg


def score_candidate(base, settings, name, seeds, screen):
    cfg = configured(base, name, settings)
    cfg["seeds"] = list(seeds)
    if screen:
        cfg["train"]["total_timesteps"] = 524_288
    else:
        cfg["train"].update(total_timesteps=1_024, n_envs=4)
        cfg["ppo"]["n_steps"] = 128
        cfg["eval"].update(freq=512, n_episodes=2)

    # The installed CPU Particle uses torch.rand. PPO reseeds it at each call.
    with torch.random.fork_rng(devices=[]):
        values = [
            float(train_seed(cfg, seed=s, progress_bar=False)["best_val_return"])
            for s in seeds
        ]
    if not all(map(isfinite, values)):
        raise ValueError(f"Non-finite validation score for {name}: {values}")
    return values


def search(base, seeds, screen, out, legacy=False):
    run_id = uuid4().hex[:8]
    out = out or Path("results/pso") / run_id
    out.mkdir(parents=True, exist_ok=False)
    print(f"Search directory: {out}", flush=True)
    save_config(base, out / "base.yaml")
    torch.manual_seed(42)
    swarm = [Particle(2, bounds=(0.0, 1.0), device="cpu") for _ in range(4)]
    x = log(BASELINE[0] / MIN_LR) / log(MAX_LR / MIN_LR)
    initial = torch.tensor([[x], [BASELINE[1] / MAX_ENTROPY]])
    swarm[0].position.copy_(initial)

    cache = {}
    best_score = -float("inf")
    with (out / "scores.csv").open("w", newline="", encoding="utf-8") as file:
        rows = csv.writer(file)
        rows.writerow(["round", "particle", "run", "cached", "learning_rate", "ent_coef",
                       *(f"seed_{s}" for s in seeds), "mean_best_val"])
        for rnd in (1, 2):
            for i, particle in enumerate(swarm, 1):
                # Match the entire position, including a stationary particle in round 2.
                # Only the historical no-config command keeps its float32 decode.
                if not legacy and torch.equal(particle.position, initial):
                    settings = BASELINE
                else:
                    settings = decode(particle.position)
                hit = settings in cache
                if not hit:
                    name = f"pso_{run_id}_r{rnd}_p{i}"
                    values = score_candidate(base, settings, name, seeds, screen)
                    cache[settings] = name, values
                name, values = cache[settings]
                score = fmean(values)
                rows.writerow([rnd, i, name, hit, *settings, *values, score])
                file.flush()
                print(f"r{rnd} p{i} {name} {settings} {values} mean={score:.3f} cached={hit}")

                # TorchSwarm minimizes cost. The policy maximizes validation return.
                if -score < particle.pbest_value.item():
                    particle.pbest_value.fill_(-score)
                    particle.pbest_position = particle.position.clone()
                if score > best_score:
                    best_score, best_settings, best_run = score, settings, name
                    best_position = particle.position.clone()

            if rnd == 1:
                for particle in swarm:
                    particle.update_velocity(best_position)
                    particle.move()

    print(f"Best: {best_run} {best_settings} mean={best_score:.3f}")
    if screen:
        # Start from the original full budget and seeds. Never decode the winner again.
        kind = "mixed" if base["train"].get("mixed_wind") else "moderate"
        winner = configured(base, f"confirm_pso_{kind}", best_settings)
        save_config(winner, out / "winner.yaml")
        print(f"Full training config: {out / 'winner.yaml'}")
    else:
        print("Smoke test only. No winner.yaml written.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, help="Full-budget PPO YAML")
    parser.add_argument("--screen-seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--screen", action="store_true", help="524,288 steps per seed")
    parser.add_argument("--out", type=Path, help="Fresh directory for search results")
    args = parser.parse_args()
    seeds = args.screen_seeds
    if min(seeds) < 0 or len(set(seeds)) != len(seeds):
        parser.error("Use distinct nonnegative screening seeds.")
    base = load_config(args.base_config or OLD_BASE)
    if base["algo"] != "ppo":
        parser.error("The base must be a PPO config.")
    if base["train"].get("mixed_wind"):
        if (base["ppo"]["hidden_sizes"] != [64, 64]
                or base["train"].get("touchdown_penalty", 0) != 0
                or base["seeds"] != [0, 16, 32]
                or base["train"]["total_timesteps"] != 1_015_808):
            parser.error("Use the plain full-budget 64x64 mixed config.")
    search(base, seeds, args.screen, args.out,
           legacy=args.base_config is None and seeds == [0])


if __name__ == "__main__":
    main()
