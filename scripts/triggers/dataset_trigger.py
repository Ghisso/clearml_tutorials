from clearml.automation import TriggerScheduler

dataset_trigger = TriggerScheduler(
    pooling_frequency_minutes=1, sync_frequency_minutes=5
)
dataset_trigger.add_dataset_trigger(
    schedule_task_id="2790e0f92472462dbdeedad83ebd491f",
    schedule_queue="default",
    name="new dataset model retraining trigger launched",
    trigger_project="ClearmlStudySessions",
    trigger_name="iris",
    trigger_on_publish=True,
    target_project="ClearmlStudySessions/triggers_and_schedules",
    task_parameters={"General/dataset_id": "${dataset.id}"},
    add_tag="triggered",
)
dataset_trigger.start_remotely(queue="services")
