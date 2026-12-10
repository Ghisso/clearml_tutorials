from clearml import Task
from clearml.automation import TriggerScheduler

# Notes:
# - The "iris" dataset must already exist when this script starts: the trigger resolves
#   the dataset projects of trigger_project when it is added.
# - Only *published* versions fire the trigger (trigger_on_publish=True).
# - The cloned training task stays in the base task's project (no target_project), so the
#   model it produces is seen by model_trigger.py, which watches "ClearmlStudySessions".

# The training task created by scripts/triggers/train_model.py (tagged "script" so the
# notebook task with the same name is not picked)
base_task = Task.get_task(
    project_name="ClearmlStudySessions", task_name="Iris training", tags=["script"]
)
if base_task is None:
    raise SystemExit("Run scripts/triggers/train_model.py once before this script")

dataset_trigger = TriggerScheduler(
    pooling_frequency_minutes=1, sync_frequency_minutes=5
)
dataset_trigger.add_dataset_trigger(
    schedule_task_id=base_task.id,
    schedule_queue="default",
    name="new dataset model retraining trigger launched",
    trigger_project="ClearmlStudySessions",
    trigger_name="iris",
    trigger_on_publish=True,
    task_parameters={"General/dataset_id": "${dataset.id}"},
    add_tag="triggered",
)
dataset_trigger.start_remotely(queue="services")
