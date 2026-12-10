from clearml import Task
from clearml.automation import TriggerScheduler


def schedule_function(task_id):
    task = Task.get_task(task_id=task_id)
    # None if the task never reported this value (e.g. a task from another lesson)
    training_accuracy = task.get_reported_single_value("training accuracy")
    if training_accuracy is not None and training_accuracy > 0.7:
        task.add_tags(["over 0.7"])


task_trigger = TriggerScheduler(pooling_frequency_minutes=1, sync_frequency_minutes=5)
task_trigger.add_task_trigger(
    # A function runs inside the trigger process itself, so no queue or target project
    schedule_function=schedule_function,
    name="task trigger launched",
    trigger_project="ClearmlStudySessions",
    # Each task fires the trigger only once, so wait until it has finished
    # and reported its metrics
    trigger_on_status=["completed"],
)
task_trigger.start_remotely(queue="services")
