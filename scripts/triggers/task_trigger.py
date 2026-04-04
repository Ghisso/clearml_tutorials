from clearml import Task
from clearml.automation import TriggerScheduler


def schedule_function(task_id):
    task = Task.get_task(task_id=task_id)
    r2 = task.get_reported_single_value("training accuracy")
    if r2 > 0.7:
        task.set_tags(task.get_tags() + ["over 0.7"])


task_trigger = TriggerScheduler(pooling_frequency_minutes=1, sync_frequency_minutes=5)
task_trigger.add_task_trigger(
    schedule_function=schedule_function,
    schedule_queue="default",
    name="task trigger launched",
    trigger_project="ClearmlStudySessions",
    target_project="ClearmlStudySessions/triggers_and_schedules",
    task_overrides={"General/task_id": "${task.id}"},
    add_tag="triggered",
)
task_trigger.start_remotely(queue="services")
