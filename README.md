# ClearML Tutorials

A lightweight tutorial repository to introduce ClearML concepts in a progressive order.

## Learning Path

Open the lessons in numerical order:

1. `notebooks/01_tasks_basics.ipynb` - Task basics, logging, artifacts
2. `notebooks/02_task_full_example.ipynb` - Full task workflow example
3. `notebooks/03_hpo.md` - HPO concepts and repository flow
4. `notebooks/04_datasets.ipynb` - Dataset versioning and data workflows
5. `notebooks/05_agents_and_queues.ipynb` - Agents, queues, and services mode
6. `notebooks/06_triggers_and_schedules.md` - Triggers and schedules from `scripts/triggers`
7. `notebooks/07_aws_autoscaler.md` - AWS autoscaler architecture and code walkthrough

## Repository Layout

```text
.
├── notebooks/               # Tutorial lessons (.ipynb and .md)
├── scripts/
│   ├── agents/              # Base task used by the agents lesson
│   ├── autoscaler/          # AWS autoscaler service script
│   ├── hpo/                 # HPO training + optimizer examples
│   └── triggers/            # Trigger/scheduler examples
├── configs/
│   ├── config.yaml          # Hydra defaults for HPO examples
│   └── templates/
│       └── aws_autoscaler_base.yaml
├── data/                    # Sample data/config for tutorials
├── pyproject.toml           # Dependencies, locked in uv.lock
├── mutable/                 # Created by lesson 4: mutable dataset copy (not tracked)
└── mutable2/                # Created by lesson 4: mutable copy of version 2 (not tracked)
```

## Quick Start

1. Install the dependencies with [uv](https://docs.astral.sh/uv/). This creates a `.venv` with the exact versions from `uv.lock` (Python 3.12):

   ```bash
   uv sync
   ```

2. Configure ClearML credentials:

   ```bash
   uv run clearml-init
   ```

3. Open the notebooks with `uv run jupyter lab` (or select the `.venv` interpreter as kernel in VS Code).

4. Start the agents used by the remote examples (lessons 3, 5 and 6), each in its own terminal:

   ```bash
   # workload tasks (training runs, HPO trials, triggered tasks); "test" is used by lesson 5
   uv run clearml-agent daemon --queue default test --create-queue
   # controller tasks (HPO optimizers, triggers) need an agent in services mode
   uv run clearml-agent daemon --services-mode --queue services --create-queue
   ```

5. Run the examples from the repository root (see each lesson for the full order):

   ```bash
   # Lesson 3: HPO
   uv run python scripts/hpo/hpo_base_training.py   # template task, runs on "default"
   uv run python scripts/hpo/hpo.py                 # or: scripts/hpo/hpo_complex.py

   # Lesson 6: triggers
   uv run python scripts/triggers/create_iris_dataset.py
   uv run python scripts/triggers/train_model.py
   uv run python scripts/triggers/update_best_model.py
   uv run python scripts/triggers/dataset_trigger.py
   uv run python scripts/triggers/model_trigger.py
   uv run python scripts/triggers/task_trigger.py
   uv run python scripts/triggers/create_iris_dataset.py   # new version: fires the triggers
   ```

The AWS autoscaler (lesson 7) starts real EC2 instances: read the lesson first, then run it with your own copy of the template, e.g. `uv run python scripts/autoscaler/aws_autoscaler.py --config-file my_autoscaler.yaml --run`.

## Documentation References

- Task fundamentals:
  <https://clear.ml/docs/latest/docs/fundamentals/task>
- HPO guides:
<https://clear.ml/docs/latest/docs/getting_started/hpo>
<https://clear.ml/docs/latest/docs/guides/optimization/hyper-parameter-optimization/examples_hyperparam_opt>
- Dataset SDK docs:
  <https://clear.ml/docs/latest/docs/clearml_data/clearml_data_sdk>
- Workers/queues terminology and services mode:
  <https://clear.ml/docs/latest/docs/fundamentals/agents_and_queues>
- Trigger/scheduler docs:
  <https://clear.ml/docs/latest/docs/getting_started/task_trigger_scheduler>
- AWS autoscaler guide:
  <https://clear.ml/docs/latest/docs/guides/services/aws_autoscaler>
