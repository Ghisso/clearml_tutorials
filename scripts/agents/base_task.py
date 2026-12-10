"""Base task for lesson 05 (agents and queues).

Run it once locally so the notebook can find it, clone it, change its parameters
and enqueue the clone for an agent to execute.
"""

from clearml import Task

task = Task.init(project_name="ClearmlStudySessions/agents", task_name="base task")

params = {
    "base_model": "MobileNetV3",
    "batch_size": 256,
    "image_size": 224,
    "lr": 1e-4,
}
task.connect(params)

# A real task would train here; printing is enough to see the overridden values
print(f"Running with parameters: {params}")
