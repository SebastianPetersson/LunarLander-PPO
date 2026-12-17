"""Compare development runs, lock validation winners and confirm them on fresh episodes."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch

from lunar_rl.agents import load_agent
from lunar_rl.evaluate import evaluate, summarize
from lunar_rl.record import record_episode, save_gif
from lunar_rl.utils import load_config

RUNS = {"fixed": "tune_ppo_mixed_lr_1e-3", "pso": "confirm_pso_mixed",
        "curriculum70": "test_ppo_mixed_curriculum_70",
        "original": "full_ppo_mixed"}
SEEDS = (0, 16, 32)
WINDS = {"calm": {"enable_wind": False},
         "moderate": {"enable_wind": True, "wind_power": 10.0, "turbulence_power": 1.0}}
COMPARE = Path("results/eval/mixed_pso_holdout_70000")
FINAL = Path("results/eval/mixed_final_80000")
LOCK = FINAL / "selection.json"
GIFS = Path("assets/wind-study")


def model(run, seed):
    return Path("models") / run / f"seed_{seed}" / "best_model.pt"


def validation(run, seed):
    path = model(run, seed)
    if not path.is_file():
        raise FileNotFoundError(path)
    curve = pd.read_csv(Path("results/curves") / run / f"seed_{seed}.csv")
    cfg = load_config(
        Path("results/curves") / run / "config.yaml"
    )

    total_steps = cfg["train"]["total_timesteps"]
    eval_freq = cfg["eval"]["freq"]

    expected_steps = list(range(0, total_steps + 1, eval_freq))

    if expected_steps[-1] != total_steps:
        expected_steps.append(total_steps)

    if curve.timesteps.tolist() != expected_steps:
        raise ValueError(
            f"Incomplete or unexpected validation schedule: {run} seed {seed}"
        )
    lower = curve[["calm_mean_return", "moderate_mean_return"]].min(axis=1, skipna=False)
    if not curve.mean_return.eq(lower).all():
        raise ValueError(f"Incorrect lower validation mean: {run} seed {seed}")
    best = curve.loc[lower.idxmax()]
    return dict(run=run, seed=seed, validation=float(best.mean_return),
                step=int(best.timesteps), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def test(root, start, entries):
    rows = []
    for item in entries:
        run, seed = item["run"], item["seed"]
        algo = load_config(Path("results/curves") / run / "config.yaml")["algo"]
        agent = load_agent(algo, model(run, seed))
        folder = root / run
        folder.mkdir(parents=True, exist_ok=True)
        row = dict(run=run, seed=seed)
        for wind, kwargs in WINDS.items():
            path = folder / f"seed_{seed}_{wind}.csv"
            print(f"{run} seed {seed} {wind} -> {path}", flush=True)
            # Resume completed evaluations only if seed block and checkpoint match.
            if path.exists():
                df = pd.read_csv(path, dtype={"sha256": str, "return": str})
                df["return"] = df["return"].map(float)
            else:
                df = evaluate(agent, n_episodes=100, seed_start=start,
                              deterministic=True, env_kwargs=kwargs)
                df["sha256"] = item["sha256"]
                tmp = path.with_suffix(".tmp")
                df.to_csv(tmp, index=False)
                tmp.replace(path)
            if (df.env_seed.tolist() != list(range(start, start + 100))
                    or not df.sha256.eq(item["sha256"]).all()):
                raise ValueError(f"Different episodes or model in {path}")
            row[wind] = summarize(df)["mean_return"]
            row[wind + "_pct"] = int(df["return"].ge(200).sum())  # exactly 100 episodes
            row[wind + "_timeouts"] = int(df.truncated.sum())
        row["lower"] = min(row["calm"], row["moderate"])
        row["target"] = (row["lower"] >= 260 and min(row["calm_pct"], row["moderate_pct"]) >= 95)
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(root / "summary.csv", index=False)
    return result


def table(df):
    lines = ["| Run | Seed | Calm mean | ≥200 | Timeouts | Moderate mean | ≥200 | Timeouts | Lower mean | Target |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in df.itertuples():
        lines.append(f"| {r.run} | {r.seed} | {r.calm:.1f} | {r.calm_pct}% | {r.calm_timeouts} "
                     f"| {r.moderate:.1f} | {r.moderate_pct}% | {r.moderate_timeouts} "
                     f"| {r.lower:.1f} | {'Yes' if r.target else 'No'} |")
    return "\n".join(lines)


def report(folder, parts):
    text = "\n\n".join(parts) + "\n"
    (folder / "report.md").write_text(text, encoding="utf-8")
    print(text)


def compare():
    entries = [validation(RUNS[k], s) for k in ("fixed", "pso") for s in SEEDS]
    cfg = load_config(Path("results/curves") / RUNS["pso"] / "config.yaml")
    ppo = cfg["ppo"]
    expected = load_config(Path("results/curves") / RUNS["fixed"] / "config.yaml")
    expected["name"] = RUNS["pso"]
    expected["ppo"].update(learning_rate=ppo["learning_rate"], ent_coef=ppo["ent_coef"])
    if cfg != expected:
        raise SystemExit("Full configs differ beyond run name, LR and entropy. Check before testing.")
    df = test(COMPARE, 70_000, entries)
    paired = df.pivot(index="seed", columns="run", values="lower")
    fixed, pso = paired[RUNS["fixed"]], paired[RUNS["pso"]]
    gain = paired["gain"] = pso - fixed
    paired.to_csv(COMPARE / "paired.csv")
    changes = ", ".join(f"{value:+.1f}" for value in gain)
    report(COMPARE, [
        "## Mixed-wind PSO comparison",
        "I screened learning rate and entropy coefficient on seeds 48 and 64 with four particles "
        "over two rounds. Each distinct pair received 524,288 steps per seed. I ranked pairs by "
        "the average of the two best lower validation means. "
        f"The winning learning rate was {ppo['learning_rate']} and the entropy coefficient was "
        f"{ppo['ent_coef']}. I retrained this pair for 1,015,808 steps per seed.",
        "Each checkpoint faced episodes 70000–70099 in each wind. Timeouts count truncations "
        "out of 100. The target requires a mean of at least 260 and at least 95 scores of "
        "200 or more in each wind for the same checkpoint.",
        table(df),
        f"The average lower mean was {fixed.mean():.1f} for the fixed settings and "
        f"{pso.mean():.1f} for the PSO settings. Paired changes for seeds 0, 16 and 32 "
        f"were {changes}, averaging **{gain.mean():+.1f}**. "
        "[Paired results](paired.csv)",
    ])


def select(choice):
    # max keeps the first seed in SEEDS on a tie in the logged validation scores.
    picks = {key: max((validation(RUNS[key], s) for s in SEEDS),
                      key=lambda row: row["validation"]) for key in ("original", choice)}
    FINAL.mkdir(parents=True, exist_ok=True)
    with LOCK.open("x", encoding="utf-8") as file:
        json.dump(picks, file, indent=2)
    print(LOCK, json.dumps(picks, indent=2))


def locked_pair():
    picks = json.loads(LOCK.read_text(encoding="utf-8"))
    original = picks["original"]
    chosen, = [item for key, item in picks.items() if key != "original"]
    return original, chosen


def verify(path):
    """Replay the submitted file with the locked settings, leaving all results untouched."""
    _, chosen = locked_pair()
    if hashlib.sha256(path.read_bytes()).hexdigest() != chosen["sha256"]:
        raise SystemExit("This file does not match the selected checkpoint in selection.json.")
    cfg = load_config(Path("results/curves") / chosen["run"] / "config.yaml")
    agent = load_agent(cfg["algo"], path)
    print(f"Verified SHA-256 for {chosen['run']}, seed {chosen['seed']}, step {chosen['step']}")
    for wind, kwargs in WINDS.items():
        episodes = evaluate(agent, n_episodes=100, seed_start=80_000,
                            deterministic=True, env_kwargs=kwargs)
        expected = pd.read_csv(FINAL / chosen["run"] / f"seed_{chosen['seed']}_{wind}.csv")
        print(f"{wind:8}  mean {episodes['return'].mean():.2f}  "
              f"scores >=200 {episodes['return'].ge(200).sum()}/100  "
              f"timeouts {episodes.truncated.sum()}")
        pd.testing.assert_frame_equal(
            episodes, expected[episodes.columns], check_exact=False, rtol=0, atol=1e-6
        )
    print("Both replays match the saved episode records.")


def record_final(agent, chosen):
    """Replay the first six final test seeds in both conditions."""
    folder = FINAL / chosen["run"]
    scores = {
        wind: pd.read_csv(folder / f"seed_{chosen['seed']}_{wind}.csv").set_index("env_seed")
        for wind in WINDS
    }
    rows = ["| Test seed | Calm | Moderate wind |", "|---:|---:|---:|"]
    for seed in range(80_000, 80_006):
        links = []
        for wind, kwargs in WINDS.items():
            frames, total = record_episode(
                agent, seed=seed, label=f"{wind.title()} {seed}", env_kwargs=kwargs
            )
            expected = scores[wind].loc[seed]
            if expected["sha256"] != chosen["sha256"] or abs(total - expected["return"]) > 1e-6:
                raise ValueError(f"Recording differs from evaluation for {wind} seed {seed}")
            path = GIFS / f"final_{seed}_{wind}.gif"
            save_gif(frames, path)
            links.append(f"[{total:.1f}](../../../{path.as_posix()})")
        rows.append(f"| {seed} | " + " | ".join(links) + " |")
    return "\n".join(rows)


def final():
    original, chosen = locked_pair()
    for item in (original, chosen):
        if validation(item["run"], item["seed"]) != item:
            raise SystemExit("A locked checkpoint or validation curve changed. Check selection.json.")
    df = test(FINAL, 80_000, [original, chosen])
    cfg = load_config(Path("results/curves") / chosen["run"] / "config.yaml")
    agent = load_agent(cfg["algo"], model(chosen["run"], chosen["seed"]))
    report(FINAL, [
        "## Final confirmation",
        f"I selected {chosen['run']} and used the highest lower validation mean to choose "
        f"one checkpoint per configuration. The selected policy scored {chosen['validation']:.3f} "
        f"on validation and the original mixed policy scored {original['validation']:.3f}. "
        "I fixed both checkpoints before testing on episodes 80000–80099 in each wind.",
        table(df),
        "The target requires a mean of at least 260 and at least 95 scores of 200 or more "
        "in each wind. Each timeout count is out of 100 episodes.",
        "[Locked checkpoints](selection.json) · [Final results](summary.csv)",
        "Each score links to a recording of the same model on one of the first six test seeds.",
        record_final(agent, chosen),
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("compare")
    commands.add_parser("select").add_argument("choice", choices=["fixed", "pso", "curriculum70"])
    commands.add_parser("final")
    commands.add_parser("verify", help="Replay the submitted checkpoint without writing results").add_argument(
        "path", type=Path
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "select":
        select(args.choice)
    elif args.action == "verify":
        verify(args.path)
    elif args.action == "compare":
        compare()
    else:
        final()
