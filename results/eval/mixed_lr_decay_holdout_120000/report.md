## Linear learning-rate decay experiment

| Run | Seed | Calm mean | ≥200 | Timeouts | Moderate mean | ≥200 | Timeouts | Lower mean | Target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| test_ppo_mixed_curriculum | 0 | 273.9 | 100% | 0 | 237.7 | 88% | 0 | 237.7 | No |
| test_ppo_mixed_curriculum | 16 | 269.3 | 100% | 0 | 229.9 | 86% | 7 | 229.9 | No |
| test_ppo_mixed_curriculum | 32 | 246.6 | 99% | 0 | 183.1 | 70% | 4 | 183.1 | No |
| test_ppo_mixed_lr_decay | 0 | 267.1 | 100% | 0 | 206.7 | 77% | 4 | 206.7 | No |
| test_ppo_mixed_lr_decay | 16 | 269.6 | 100% | 0 | 218.5 | 82% | 2 | 218.5 | No |
| test_ppo_mixed_lr_decay | 32 | 262.1 | 100% | 0 | 225.5 | 87% | 4 | 225.5 | No |

Fixed LR lower mean 216.89

LR decay lower mean 216.92

Average paired gain +0.03
