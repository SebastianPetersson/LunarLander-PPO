## Recurrent PPO experiment

| Run | Seed | Calm mean | ≥200 | Timeouts | Moderate mean | ≥200 | Timeouts | Lower mean | Target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| test_ppo_mixed_curriculum_70 | 0 | 271.1 | 100% | 0 | 249.6 | 89% | 4 | 249.6 | No |
| test_ppo_mixed_curriculum_70 | 16 | 242.1 | 97% | 0 | 219.5 | 86% | 2 | 219.5 | No |
| test_ppo_mixed_curriculum_70 | 32 | 258.4 | 100% | 0 | 220.0 | 81% | 6 | 220.0 | No |
| test_ppo_mixed_lstm | 0 | 74.4 | 17% | 2 | -9.7 | 12% | 0 | -9.7 | No |
| test_ppo_mixed_lstm | 16 | 242.6 | 96% | 0 | 175.3 | 62% | 3 | 175.3 | No |
| test_ppo_mixed_lstm | 32 | 253.4 | 99% | 0 | 202.5 | 74% | 0 | 202.5 | No |

Feedforward PPO lower mean 229.70

Recurrent PPO lower mean 122.70

Average paired gain -107.00
