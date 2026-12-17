## Curriculum learning experiment

| Run | Seed | Calm mean | ≥200 | Timeouts | Moderate mean | ≥200 | Timeouts | Lower mean | Target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| test_ppo_mixed_2m | 0 | 243.5 | 95% | 1 | 217.9 | 87% | 2 | 217.9 | No |
| test_ppo_mixed_2m | 16 | 264.0 | 100% | 0 | 213.3 | 79% | 7 | 213.3 | No |
| test_ppo_mixed_2m | 32 | 247.3 | 94% | 5 | 207.2 | 79% | 8 | 207.2 | No |
| test_ppo_mixed_curriculum | 0 | 274.6 | 100% | 0 | 222.1 | 81% | 3 | 222.1 | No |
| test_ppo_mixed_curriculum | 16 | 270.7 | 100% | 0 | 224.0 | 84% | 6 | 224.0 | No |
| test_ppo_mixed_curriculum | 32 | 248.0 | 100% | 0 | 193.5 | 75% | 2 | 193.5 | No |

Standard training lower mean 212.83

Curriculum lower mean 213.18

Average paired gain +0.35
