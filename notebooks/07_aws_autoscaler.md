# Lesson 7: AWS Autoscaler Service

This lesson explains the AWS autoscaler implementation in `scripts/autoscaler/aws_autoscaler.py`.

## Official docs used

- AWS autoscaler service guide: <https://clear.ml/docs/latest/docs/guides/services/aws_autoscaler>
- Services mode context: <https://clear.ml/docs/latest/docs/fundamentals/agents_and_queues/#services-mode>

## Repository code map

- Main script: `scripts/autoscaler/aws_autoscaler.py`
- Base template config: `configs/templates/aws_autoscaler_base.yaml`

## What the script does

The script is a service controller that:

1. Collects AWS and execution configuration (wizard or YAML file).
2. Stores config in a ClearML Task (hyperparameters + configuration object).
3. Optionally enqueues itself to `services` with `--remote`.
4. Creates autoscaler objects (`AWSDriver`, `ScalerConfig`, `AutoScaler`).
5. Starts the control loop that spins instances up/down based on queue pressure and idleness.

```mermaid
flowchart TD
    A[Run aws_autoscaler.py] --> B{--config-file exists?}
    B -->|Yes| C[Load YAML config]
    B -->|No| D[Run interactive wizard]
    C --> E[Task.init in DevOps project]
    D --> E
    E --> F[Task.connect hyper_params]
    F --> G[Task.set_configuration_object General]
    G --> H{--remote?}
    H -->|Yes| I[execute_remotely queue=services]
    H -->|No| J[Create driver/config locally]
    I --> J
    J --> K[AWSDriver.from_config]
    K --> L[ScalerConfig.from_config]
    L --> M[AutoScaler.start]
```

## Script structure details

### CLI layer

The script defines three flags:

- `--run`: run autoscaler after configuration.
- `--remote`: enqueue autoscaler task on services queue.
- `--config-file`: config file path (default `aws_autoscaler.yaml`).

This is consistent with ClearML docs that describe local run and remote/service execution modes.

### Configuration capture

The wizard gathers:

- AWS credentials and region.
- git credentials for agent-side repo cloning.
- default docker image.
- EC2 resource templates (instance type, AMI, EBS, SGs, key pair).
- queue budgets (instance-type quotas per queue).
- lifecycle settings (idle timeout, polling interval).

### ClearML task binding

The script stores config in two places:

- Hyperparameters via `Task.connect(...)`.
- Configuration object `General` via `Task.set_configuration_object(...)`.

This matches the official guide and allows changing runtime behavior from the UI.

## Operational model

```mermaid
flowchart LR
    A[Pending tasks in ClearML queues] --> B[Autoscaler polls state]
    B --> C{Need more workers?}
    C -->|Yes| D[Launch EC2 instances]
    C -->|No| E{Instances idle too long?}
    E -->|Yes| F[Terminate instances]
    E -->|No| B
    D --> B
    F --> B
```

## Practical notes for this repo

- The script currently initializes as a service Task under project `DevOps`.
- `--remote` targets queue `services`, so you need a services-mode agent there.
- Keep credentials secure and prefer IAM roles where possible for production use.

## How to run

- Local interactive run:
  - `python scripts/autoscaler/aws_autoscaler.py --run`
- Remote service run:
  - `python scripts/autoscaler/aws_autoscaler.py --remote`

Both modes are documented in the official ClearML AWS autoscaler guide.
