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
│   ├── autoscaler/          # AWS autoscaler service script
│   ├── hpo/                 # HPO training + optimizer examples
│   └── triggers/            # Trigger/scheduler examples
├── configs/
│   ├── config.yaml          # Hydra defaults for HPO examples
│   └── templates/
│       └── aws_autoscaler_base.yaml
├── data/                    # Sample data/config for tutorials
├── mutable/                 # Mutable dataset example data
└── mutable2/                # Mutable dataset example data (version 2)
```

## Quick Start

1. Install dependencies:

```bash
pip install clearml hydra-core omegaconf pandas scikit-learn joblib tensorflow pyyaml
```

1. Configure ClearML credentials:

```bash
clearml-init
```

1. Run examples:

```bash
python scripts/hpo/hpo_base_training.py
python scripts/hpo/hpo.py
python scripts/hpo/hpo_complex.py
python scripts/autoscaler/aws_autoscaler.py --run
```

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
