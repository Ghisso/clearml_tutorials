# Lesson 3: Hyperparameter Optimization (HPO) with ClearML

This lesson explains how HPO is implemented in this repository and how it maps to the official ClearML workflow.

## Official docs used

- Getting started HPO: <https://clear.ml/docs/latest/docs/getting_started/hpo>
- HPO code example and API usage: <https://clear.ml/docs/latest/docs/guides/optimization/hyper-parameter-optimization/examples_hyperparam_opt>
- Services mode guidance: <https://clear.ml/docs/latest/docs/fundamentals/agents_and_queues/#services-mode>

## Repository code map

- Baseline training task: `scripts/hpo/hpo_base_training.py`
- Simple HPO script: `scripts/hpo/hpo.py`
- Config-driven HPO script: `scripts/hpo/hpo_complex.py`
- Dataclass config objects: `scripts/hpo/config.py`
- Hydra defaults: `configs/config.yaml`

## End-to-end flow

```mermaid
flowchart TD
    A[Run baseline training script] --> B[Task stored in ClearML Server]
    B --> C[Run HPO script]
    C --> D[Create optimizer Task\nTaskTypes.optimizer]
    D --> E[Select search strategy\nOptuna or BOHB or RandomSearch]
    E --> F[Create HyperParameterOptimizer]
    F --> G[Clone template task with new params]
    G --> H[Enqueue clones on execution queue]
    H --> I[Agents execute clones]
    I --> J[Optimizer monitors objective metric]
    J --> K[Top experiments returned]
```

## How each script contributes

### 1) Baseline training

`scripts/hpo/hpo_base_training.py`:

- Initializes a regular training Task.
- Connects parameters from `TrainingConfig`.
- Uses `task.execute_remotely(queue_name=...)` so runs are agent-friendly.
- Logs metrics used by HPO (`validation: epoch_loss` in this repo's setup).

### 2) Simple HPO controller

`scripts/hpo/hpo.py`:

- Creates an optimizer Task (`Task.TaskTypes.optimizer`).
- Connects arguments so `template_task_id` can be changed later from UI.
- Defines search space with `UniformIntegerParameterRange` and `DiscreteParameterRange`.
- Builds `HyperParameterOptimizer` and launches optimization.

Search strategy fallback is doc-aligned:

```mermaid
flowchart TD
    A[Try import OptimizerOptuna] -->|success| B[Use Optuna]
    A -->|ImportError| C[Try import OptimizerBOHB]
    C -->|success| D[Use BOHB]
    C -->|ImportError| E[Use RandomSearch]
```

### 3) Config-driven HPO

`scripts/hpo/hpo_complex.py` + `scripts/hpo/config.py`:

- Uses Hydra + dataclasses for a cleaner and reproducible setup.
- Reads `HPOConfig` from `configs/config.yaml` via `@hydra.main(...)`.
- Finds the template task (by ID if `template_task_id` is set, otherwise the latest `HPO base` task) and fails with a clear message if it does not exist.
- Any field can be overridden from the command line, e.g. `uv run python scripts/hpo/hpo_complex.py hpo.total_max_jobs=6 hpo.template_task_id=<id>`.
- Uploads `best_tasks` artifact containing top task IDs.

## Parameters and objective in this repo

- Objective title: `epoch_loss`
- Objective series: `validation: epoch_loss`
- Objective sign: `min_global`
- Example queue: `default`
- Concurrency and budgets are controlled with:
  - `max_number_of_concurrent_tasks`
  - `time_limit_per_job`
  - `total_max_jobs`

## Queue and services notes

The HPO controller (optimizer task) is long-running and mostly idle, so both scripts enqueue it on the `services` queue (`execute_remotely(queue_name="services", exit_process=True)`): the local process exits right away and an agent in services mode runs the controller. The trials it spawns go to the `default` queue.

Don't put the controller on the trials' queue: with a single agent on `default`, the controller would occupy the only worker and its trials would never start.

## Run order

1. Start an agent on `default` and a services-mode agent on `services` (see the README).
2. Run and register base training task from `scripts/hpo/hpo_base_training.py` (it runs on `default`).
3. Optionally set `template_task_id` (UI or config); by default the latest `HPO base` task is used.
4. Run either:
   - `scripts/hpo/hpo.py` (simple), or
   - `scripts/hpo/hpo_complex.py` (config-driven).
5. Monitor optimizer Task and spawned trials in ClearML UI.
