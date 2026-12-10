from dataclasses import dataclass, field
from typing import Any, List, Optional

from hydra.core.config_store import ConfigStore


@dataclass
class TrainingConfig:
    project_name: str = "ClearmlStudySessions/HPO"
    task_name: str = "HPO base"
    execution_queue: str = "default"
    batch_size: int = 128
    epochs: int = 6
    layer_1: int = 512
    layer_2: int = 512
    layer_3: int = 10
    lr: float = 1e-4


@dataclass
class HPOConfig:
    # Leave template_task_id empty to use the latest task named template_task_name
    # in template_project_name (i.e. the task created by hpo_base_training.py),
    # or pass one explicitly: python scripts/hpo/hpo_complex.py hpo.template_task_id=<id>
    template_task_id: Optional[str] = None
    template_project_name: str = "ClearmlStudySessions/HPO"
    template_task_name: str = "HPO base"
    run_as_service: bool = True
    # Queue for the optimizer (controller) task itself. It must be served by an agent
    # in services mode, otherwise the controller blocks the worker its trials need.
    controller_queue: str = "services"
    project_name: str = "ClearmlStudySessions/HPO_complex"
    task_name: str = "HPO"
    execution_queue: str = "default"
    objective_metric_title: str = "epoch_loss"
    objective_metric_series: str = "validation: epoch_loss"
    objective_metric_sign: str = "min_global"
    max_number_of_concurrent_tasks: int = 3
    save_top_k_tasks_only: int = 5
    time_limit_per_job: float = 30.0
    pool_period_min: float = 1.0
    total_max_jobs: int = 50
    report_period: float = 1.0
    time_limit_minutes: float = 360.0
    uniform_integer_params: List[Any] = field(
        default_factory=lambda: [
            ("General/layer_1", 128, 512, 128),
            ("General/layer_2", 128, 512, 128),
        ]
    )
    discrete_params: List[Any] = field(
        default_factory=lambda: [
            ("General/batch_size", [96, 128, 160]),
            ("General/epochs", [30]),
        ]
    )


cs = ConfigStore.instance()
cs.store(name="training_config", group="training", node=TrainingConfig)
cs.store(name="hpo_config", group="hpo", node=HPOConfig)
