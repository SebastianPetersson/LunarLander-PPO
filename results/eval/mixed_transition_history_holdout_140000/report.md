## Transition history experiment

| Run | Seed | Calm mean | ≥200 | Timeouts | Moderate mean | ≥200 | Timeouts | Lower mean | Target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| test_ppo_mixed_curriculum_70 | 0 | 270.2 | 100% | 0 | 236.4 | 87% | 6 | 236.4 | No |
| test_ppo_mixed_curriculum_70 | 16 | 239.5 | 95% | 1 | 209.4 | 81% | 3 | 209.4 | No |
| test_ppo_mixed_curriculum_70 | 32 | 257.3 | 100% | 0 | 233.7 | 90% | 3 | 233.7 | No |
| test_ppo_mixed_transition_history | 0 | 263.5 | 100% | 0 | 232.0 | 90% | 3 | 232.0 | No |
| test_ppo_mixed_transition_history | 16 | 264.3 | 100% | 0 | 224.7 | 84% | 1 | 224.7 | No |
| test_ppo_mixed_transition_history | 32 | 227.2 | 85% | 14 | 214.3 | 73% | 13 | 214.3 | No |

Standard observations lower mean 226.51

Transition history lower mean 223.66

Average paired gain -2.85
