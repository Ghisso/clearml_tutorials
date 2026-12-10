from clearml import Task
from clearml.automation import TriggerScheduler

model_trigger = TriggerScheduler(pooling_frequency_minutes=1, sync_frequency_minutes=5)
print("Getting base task id")
base_task = Task.get_task(
    project_name="ClearmlStudySessions/triggers_and_schedules",
    task_name="update best model",
)
if base_task is None:
    raise SystemExit(
        "Run scripts/triggers/update_best_model.py once before this script"
    )
print(f"Base task id : {base_task.id}")
model_trigger.add_model_trigger(
    schedule_task_id=base_task.id,
    schedule_queue="default",
    name="model comparison trigger launched",
    trigger_project="ClearmlStudySessions",
    trigger_name="Iris training - iris_svm",
    target_project="ClearmlStudySessions/triggers_and_schedules",
    add_tag="triggered",
    task_parameters={"General/model_id": "${model.id}"},
)
model_trigger.start_remotely(queue="services")
