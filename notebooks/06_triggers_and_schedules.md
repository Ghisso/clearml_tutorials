# Lesson 6: Triggers and Schedules

This lesson explains the trigger/scheduler code under `scripts/triggers`.

## Official docs used

- TriggerScheduler API: <https://clear.ml/docs/latest/docs/references/sdk/trigger>
- TaskScheduler API: <https://clear.ml/docs/latest/docs/references/sdk/scheduler>
- Services mode: <https://clear.ml/docs/latest/docs/fundamentals/agents_and_queues/#services-mode>

## Repository code map

- Dataset setup (creates and publishes a new `iris` version on each run): `scripts/triggers/create_iris_dataset.py`
- Training producer task: `scripts/triggers/train_model.py`
- Dataset-based trigger: `scripts/triggers/dataset_trigger.py`
- Model-based trigger: `scripts/triggers/model_trigger.py`
- Task-based trigger: `scripts/triggers/task_trigger.py`
- Post-trigger model selection logic: `scripts/triggers/update_best_model.py`

## Core concept

- `TriggerScheduler` reacts to events.
- `TaskScheduler` runs cron-like periodic schedules.

In this repo, implemented examples focus on `TriggerScheduler`.

```mermaid
flowchart LR
    A[Event in ClearML] --> B[TriggerScheduler polling loop]
    B --> C{Trigger condition matched?}
    C -->|No| B
    C -->|Yes| D[Clone task or call schedule_function]
    D --> E[Send to schedule queue]
    E --> F[Agent executes task]
```

## Trigger examples in this repo

### Dataset trigger

`scripts/triggers/dataset_trigger.py`:

- Watches datasets from project `ClearmlStudySessions`.
- Filters by dataset name `iris`.
- Uses `trigger_on_publish=True`: only published versions fire it.
- Clones the `Iris training` task created by `train_model.py` and launches it on queue `default`.
- Passes dataset ID through task params: `General/dataset_id = ${dataset.id}`.
- The `iris` dataset must exist before the trigger starts: dataset projects are resolved when the trigger is added.

### Model trigger

`scripts/triggers/model_trigger.py`:

- Resolves a base task (`update best model`) and uses its task ID.
- Watches for model events on `Iris training - iris_svm`.
- Injects model ID via `General/model_id = ${model.id}`.

### Task trigger

`scripts/triggers/task_trigger.py`:

- Uses `schedule_function(task_id)` callback, which runs inside the trigger process (no queue involved).
- Fires on tasks that reach `completed` (`trigger_on_status=["completed"]`): each task fires a trigger only once, so it must wait until the metric is reported.
- Reads metric (`training accuracy`) from the triggering task.
- Applies a tag (`over 0.7`) when threshold is met.

## Supporting training and model update flow

`train_model.py` and `update_best_model.py` define a simple MLOps loop:

```mermaid
sequenceDiagram
    participant DS as Dataset
    participant TM as train_model.py
    participant M as Model
    participant TR as model_trigger.py
    participant UB as update_best_model.py

    DS->>TM: New or selected dataset_id
    TM->>M: Train and log model + metrics
    M->>TR: Model event detected
    TR->>UB: Launch update_best_model task with ${model.id}
    UB->>UB: Compare current model vs tagged best
    UB->>M: Update best tag if improved
```

## Why `start_remotely(queue="services")`

All trigger scripts call `start_remotely(queue="services")`. This aligns with ClearML guidance: orchestration/service tasks should run on a services queue serviced by an agent in services mode.

## Minimal usage order

1. Ensure at least one agent serves `default` (for workload tasks).
2. Ensure one services-mode agent serves `services` (for trigger controller tasks).
3. Create and publish the first `iris` dataset version: `scripts/triggers/create_iris_dataset.py`.
4. Run the training task once: `scripts/triggers/train_model.py` (the dataset trigger clones it).
5. Run `scripts/triggers/update_best_model.py` once: it tags the model as `best` if no model has that tag yet, and creates the task the model trigger clones.
6. Launch needed triggers:
   - `scripts/triggers/dataset_trigger.py`
   - `scripts/triggers/model_trigger.py`
   - `scripts/triggers/task_trigger.py`
7. Run `scripts/triggers/create_iris_dataset.py` again: the new published version retrains the model, the new model launches `update best model`, and the completed training task gets the `over 0.7` tag.
8. Observe generated tasks and tags in the ClearML UI.
