# Guided Action Flow

Research repo for adding Q-guided flow sampling to a VLA policy.

Current scope:

- Base policy: `lerobot/smolvla_base`
- First benchmark: `LIBERO`
- Main method: test-time `Q` guidance during flow-based action-chunk sampling
- Local machine role: repository and experiment scaffolding
- 8GB RTX 4070 machine role: model download, rollout, critic training, evaluation

This repo intentionally keeps `SmolVLA`, `LeRobot`, and `LIBERO` as external dependencies. The code here should contain only the project-specific adapters, rewards, critics, guidance logic, and experiment scripts.

## Layout

```text
.
├── configs/
│   ├── benchmarks/        # LIBERO benchmark configs
│   ├── experiments/       # end-to-end experiment configs
│   ├── policy/            # SmolVLA loading and adapter configs
│   └── reward/            # sparse/dense/composite reward configs
├── docs/                  # architecture notes and setup plans
├── scripts/               # CLI entry points
├── src/guided_action_flow/
│   ├── benchmarks/        # env adapters, first target: LIBERO
│   ├── critics/           # action-chunk Q models and ensembles
│   ├── guidance/          # Q-guided flow sampler logic
│   ├── policies/          # SmolVLA / LeRobot adapter layer
│   ├── rewards/           # reward interfaces and LIBERO reward wrappers
│   ├── training/          # critic training utilities
│   ├── evaluation/        # rollout and metrics utilities
│   └── utils/
├── tests/
├── third_party/           # local clones: lerobot, LIBERO
├── data/                  # datasets and generated rollouts, gitignored
├── checkpoints/           # model and critic checkpoints, gitignored
└── runs/                  # logs and experiment outputs, gitignored
```

## Dependency Policy

Use `third_party/` for source checkouts:

- `third_party/lerobot`
- `third_party/LIBERO`

Do not vendor these repositories into `src/`. Pin their commits in `docs/setup.md` once the first working experiment is confirmed.

## Docs For The Experiment Machine

- `docs/project_overview.md`: what this project is trying to prove and what is out of scope.
- `docs/agent_4070_libero_runbook.md`: step-by-step setup for a clean 4070 machine.
- `docs/upstream_repos.md`: where clean upstream repos live and how to keep them separated from project code.
- `docs/project_names.md`: neutral project name options.
- `docs/experiment_plan.md`: staged LIBERO experiment ladder.

## Minimal Experiment Ladder

1. Run base SmolVLA on one LIBERO task.
2. Collect rollouts with LIBERO sparse success and any task-observable diagnostics.
3. Train an action-chunk critic.
4. Validate critic ranking with `best-of-N` action chunk reranking.
5. Add final-action gradient refinement.
6. Add full Q-guided flow sampling inside the flow denoising loop.
