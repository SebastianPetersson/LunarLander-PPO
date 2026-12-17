import numpy as np
import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from lunar_rl.agents import load_agent
from lunar_rl.train import train_seed
from lunar_rl.validation import evaluate_conditions


def test_recurrent_training_and_checkpoint_selection(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    conditions = {
        "calm": {"enable_wind": False},
        "moderate": {"enable_wind": True, "wind_power": 10.0, "turbulence_power": 1.0},
    }
    cfg = {
        "name": "recurrent_test",
        "algo": "recurrent_ppo",
        "env": {"enable_wind": False},
        "train": {
            "n_envs": 2, "total_timesteps": 512, "mixed_wind": True,
            "curriculum": True, "stage_steps": 128, "final_wind_probability": 0.7,
        },
        "eval": {"freq": 256, "n_episodes": 1, "seed_start": 1000, "conditions": conditions},
        "ppo": {"n_steps": 64, "batch_size": 64, "n_epochs": 1, "sequence_length": 16},
    }
    result = train_seed(cfg, seed=0, progress_bar=False)
    curve = pd.read_csv("results/curves/recurrent_test/seed_0.csv")
    assert curve.timesteps.tolist() == [0, 256, 512]
    lower = curve[["calm_mean_return", "moderate_mean_return"]].min(axis=1)
    np.testing.assert_allclose(curve.mean_return, lower)
    np.testing.assert_allclose(result["best_val_return"], lower.max(), atol=0.00051)

    events = EventAccumulator("runs/recurrent_test/seed_0").Reload()
    wind = events.Scalars("train/wind_probability")
    assert [point.step for point in wind] == [0, 128, 256, 384]
    np.testing.assert_allclose([point.value for point in wind], [0, 0.5, 0.5, 0.7])

    for kind, expected in [("best", lower.max()), ("final", lower.iloc[-1])]:
        agent = load_agent("recurrent_ppo", f"models/recurrent_test/seed_0/{kind}_model.pt")
        scores = evaluate_conditions(agent, conditions, n_episodes=1, seed_start=1000)
        actual = min(row["mean_return"] for row in scores.values())
        np.testing.assert_allclose(actual, expected, atol=0.00051)
