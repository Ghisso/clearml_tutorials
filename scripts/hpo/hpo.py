# Adapted from ClearML's official example:
# https://github.com/clearml/clearml/blob/master/examples/optimization/hyper-parameter-optimization/hyper_parameter_optimizer.py
# Licensed under the Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0).
# Modified for this tutorial.
import logging

from clearml import Task
from clearml.automation import (
    DiscreteParameterRange,
    HyperParameterOptimizer,
    RandomSearch,
    UniformIntegerParameterRange,
)

# trying to load Bayesian optimizer package
try:
    from clearml.automation.optuna import OptimizerOptuna  # noqa

    aSearchStrategy = OptimizerOptuna
except ImportError:
    try:
        from clearml.automation.hpbandster import OptimizerBOHB  # noqa

        aSearchStrategy = OptimizerBOHB
    except ImportError:
        logging.getLogger().warning(
            "Apologies, it seems you do not have 'optuna' or 'hpbandster' installed, "
            "we will be using RandomSearch strategy instead"
        )
        aSearchStrategy = RandomSearch


def job_complete_callback(
    job_id,  # type: str
    objective_value,  # type: float
    objective_iteration,  # type: int
    job_parameters,  # type: dict
    top_performance_job_id,  # type: str
):
    print(
        "Job completed!", job_id, objective_value, objective_iteration, job_parameters
    )
    if job_id == top_performance_job_id:
        print(
            "WOOT WOOT we broke the record! Objective reached {}".format(
                objective_value
            )
        )


# Connecting ClearML with the current process,
# from here on everything is logged automatically
task = Task.init(
    project_name="ClearmlStudySessions/HPO",
    task_name="HPO",
    task_type=Task.TaskTypes.optimizer,
    reuse_last_task_id=False,
)

# experiment template to optimize in the hyper-parameter optimization
args = {
    "template_task_id": None,
    "run_as_service": True,
}
args = task.connect(args)

# Get the template task experiment that we want to optimize
if not args["template_task_id"]:
    template_task = Task.get_task(
        project_name="ClearmlStudySessions/HPO", task_name="HPO base"
    )
    if template_task is None:
        raise SystemExit(
            "Template task 'HPO base' not found: run scripts/hpo/hpo_base_training.py first"
        )
    args["template_task_id"] = template_task.id

# Set default queue name for the Training tasks themselves.
# later can be overridden in the UI
execution_queue = "default"

# Example use case:
an_optimizer = HyperParameterOptimizer(
    # This is the experiment we want to optimize
    base_task_id=args["template_task_id"],
    # here we define the hyper-parameters to optimize
    # Notice: The parameter name should exactly match what you see in the UI: <section_name>/<parameter>
    # For Example, here we see in the base experiment a section Named: "General"
    # under it a parameter named "batch_size", this becomes "General/batch_size"
    # If you have `argparse` for example, then arguments will appear under the "Args" section,
    # and you should instead pass "Args/batch_size"
    hyper_parameters=[
        UniformIntegerParameterRange(
            "General/layer_1", min_value=128, max_value=512, step_size=128
        ),
        UniformIntegerParameterRange(
            "General/layer_2", min_value=128, max_value=512, step_size=128
        ),
        DiscreteParameterRange("General/batch_size", values=[96, 128, 160]),
        DiscreteParameterRange("General/epochs", values=[30]),
    ],
    # this is the objective metric we want to maximize/minimize
    objective_metric_title="epoch_loss",
    objective_metric_series="validation: epoch_loss",
    # now we decide if we want to maximize it or minimize it (accuracy we maximize)
    objective_metric_sign="min_global",
    # let us limit the number of concurrent experiments,
    # this in turn will make sure we do dont bombard the scheduler with experiments.
    # if we have an auto-scaler connected, this, by proxy, will limit the number of machine
    max_number_of_concurrent_tasks=3,
    # this is the optimizer class (actually doing the optimization)
    # Available strategies: GridSearch, RandomSearch, OptimizerOptuna or OptimizerBOHB (see the import above)
    optimizer_class=aSearchStrategy,
    # Select an execution queue to schedule the experiments for execution
    execution_queue=execution_queue,
    # If specified all Tasks created by the HPO process will be created under the `spawned_project` project
    spawn_project=None,  # 'HPO spawn project',
    # If specified only the top K performing Tasks will be kept, the others will be automatically archived
    save_top_k_tasks_only=5,  # 5,
    # Optional: Limit the execution time of a single experiment, in minutes.
    # (this is optional, and if using  OptimizerBOHB, it is ignored)
    time_limit_per_job=10.0,
    # Check the experiments every 12 seconds is way too often, we should probably set it to 5 min,
    # assuming a single experiment is usually hours...
    pool_period_min=0.2,
    # set the maximum number of jobs to launch for the optimization, default (None) unlimited
    # If OptimizerBOHB is used, it defined the maximum budget in terms of full jobs
    # basically the cumulative number of iterations will not exceed total_max_jobs * max_iteration_per_job
    total_max_jobs=10,
    # set the minimum number of iterations for an experiment, before early stopping.
    # Does not apply for simple strategies such as RandomSearch or GridSearch
    min_iteration_per_job=9,
    # Set the maximum number of iterations for an experiment to execute
    # (This is optional, unless using OptimizerBOHB where this is a must)
    max_iteration_per_job=30,
)

# if we are running as a service, just enqueue ourselves into the services queue and let it run the optimization
if args["run_as_service"]:
    # Enqueue this controller on the services queue and exit the local process:
    # the services-mode agent picks it up and runs the optimization from there.
    # Don't use the trials' queue ("default"): with a single agent, the controller would
    # occupy the only worker and its trials would never start.
    task.execute_remotely(queue_name="services", exit_process=True)

# report every 12 seconds, this is way too often, but we are testing here
an_optimizer.set_report_period(0.2)
# start the optimization process, callback function to be called every time an experiment is completed
# this function returns immediately
an_optimizer.start(job_complete_callback=job_complete_callback)
# You can also use the line below instead to run all the optimizer tasks locally, without using queues or agent
# an_optimizer.start_locally(job_complete_callback=job_complete_callback)
# set the time limit for the optimization process (2 hours)
an_optimizer.set_time_limit(in_minutes=120.0)
# wait until process is done (notice we are controlling the optimization process in the background)
an_optimizer.wait()
# optimization is completed, print the top performing experiments id
top_exp = an_optimizer.get_top_experiments(top_k=3)
print([t.id for t in top_exp])
# make sure background optimization stopped
an_optimizer.stop()

print("We are done, good bye")
