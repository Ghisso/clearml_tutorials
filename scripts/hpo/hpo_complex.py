# Adapted from ClearML's official example:
# https://github.com/clearml/clearml/blob/master/examples/optimization/hyper-parameter-optimization/hyper_parameter_optimizer.py
# Licensed under the Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0).
# Modified for this tutorial.
# pylint: disable=missing-module-docstring
from typing import Optional

import hydra
from config import HPOConfig
from omegaconf import DictConfig, OmegaConf


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def run_hpo(cfg: DictConfig) -> str:
    """
    This function wraps the HPO function in order to get the Hydra config and pass it to HPO function.
    Returns:
        best_experiment_id: Id of the best experiment
    """
    hpo_config = HPOConfig(**OmegaConf.to_container(cfg.hpo))
    best_experiment_id = hpo(hpo_config=hpo_config)
    return best_experiment_id


# This will run the HPO and return the id of the best performing task
def hpo(hpo_config: HPOConfig) -> Optional[str]:
    """
    This function actually starts the HPO process.
    Returns:
        best_experiment_id: Id of the best experiment
    """

    import logging  # pylint: disable=import-outside-toplevel
    import sys  # pylint: disable=import-outside-toplevel

    from clearml import Task  # pylint: disable=import-outside-toplevel
    from clearml.automation import (  # pylint: disable=import-outside-toplevel
        DiscreteParameterRange,
        HyperParameterOptimizer,
        UniformIntegerParameterRange,
    )

    try:
        from clearml.automation.optuna import OptimizerOptuna

        aSearchStrategy = OptimizerOptuna
    except ImportError:
        try:
            from clearml.automation.hpbandster import OptimizerBOHB

            aSearchStrategy = OptimizerBOHB
        except ImportError:
            logging.getLogger().warning(
                "Apologies, it seems you do not have 'optuna' or 'hpbandster' installed, "
                "we will be using RandomSearch strategy instead"
            )
            from clearml.automation import RandomSearch

            aSearchStrategy = RandomSearch

    def job_complete_callback(
        job_id,  # type: str
        objective_value,  # type: float
        objective_iteration,  # type: int
        job_parameters,  # type: dict
        top_performance_job_id,  # type: str
    ):
        print(
            "Job completed!",
            job_id,
            objective_value,
            objective_iteration,
            job_parameters,
        )
        if job_id == top_performance_job_id:
            print(f"New best objective reached : {objective_value}")

    # Connecting ClearML with the current process,
    # from here on everything is logged automatically
    Task.init(
        project_name=hpo_config.project_name,
        task_name=hpo_config.task_name,
        task_type=Task.TaskTypes.optimizer,
        reuse_last_task_id=False,
    )

    Task.current_task().connect(hpo_config, name="HPO")

    # Get the template task experiment that we want to optimize.
    # Task.get_task raises ValueError for an unknown ID and returns None for an unknown name.
    try:
        if hpo_config.template_task_id:
            template_task = Task.get_task(task_id=hpo_config.template_task_id)
        else:
            template_task = Task.get_task(
                project_name=hpo_config.template_project_name,
                task_name=hpo_config.template_task_name,
            )
    except ValueError:
        template_task = None
    if template_task is None:
        message = (
            f"Could not find template task (id={hpo_config.template_task_id!r}, "
            f"project={hpo_config.template_project_name!r}, "
            f"name={hpo_config.template_task_name!r}). "
            "Run scripts/hpo/hpo_base_training.py first."
        )
        logging.getLogger().critical(message)
        Task.current_task().mark_failed(status_text=message)
        sys.exit(-1)

    # Set up the parameters from the config
    uniform_integer_params = [
        UniformIntegerParameterRange(
            name=param[0], min_value=param[1], max_value=param[2], step_size=param[3]
        )
        for param in hpo_config.uniform_integer_params
    ]
    discrete_params = [
        DiscreteParameterRange(name=param[0], values=param[1])
        for param in hpo_config.discrete_params
    ]

    # Create the optimizer object
    an_optimizer = HyperParameterOptimizer(
        base_task_id=template_task.id,
        hyper_parameters=[*uniform_integer_params, *discrete_params],
        objective_metric_title=hpo_config.objective_metric_title,
        objective_metric_series=hpo_config.objective_metric_series,
        objective_metric_sign=hpo_config.objective_metric_sign,
        max_number_of_concurrent_tasks=hpo_config.max_number_of_concurrent_tasks,
        optimizer_class=aSearchStrategy,
        execution_queue=hpo_config.execution_queue,
        spawn_project=hpo_config.project_name + "/HPO2",
        save_top_k_tasks_only=hpo_config.save_top_k_tasks_only,
        time_limit_per_job=hpo_config.time_limit_per_job,
        pool_period_min=hpo_config.pool_period_min,
        total_max_jobs=hpo_config.total_max_jobs,
        min_iteration_per_job=None,
        max_iteration_per_job=None,
    )

    if hpo_config.run_as_service:
        # Enqueue this controller on the services queue and exit the local process:
        # the services-mode agent picks it up and runs the optimization from there.
        Task.current_task().execute_remotely(
            queue_name=hpo_config.controller_queue, exit_process=True
        )

    # Start HPO
    an_optimizer.set_report_period(hpo_config.report_period)
    an_optimizer.start(job_complete_callback=job_complete_callback)
    an_optimizer.set_time_limit(in_minutes=hpo_config.time_limit_minutes)
    an_optimizer.wait()
    top_exp = an_optimizer.get_top_experiments(top_k=5)
    print([t.id for t in top_exp])
    an_optimizer.stop()
    Task.current_task().upload_artifact("best_tasks", {"best": [t.id for t in top_exp]})

    if not top_exp:
        logging.getLogger().warning("No experiment reported the objective metric")
        return None
    return top_exp[0].id


if __name__ == "__main__":
    run_hpo()  # pylint: disable=no-value-for-parameter
