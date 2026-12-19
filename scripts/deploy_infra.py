"""CDK app: the AWS Batch stack that runs Scholar-Lens jobs.

``cdk synth|diff|deploy`` executes this file (see ``cdk.json``). It only builds
the CloudFormation template; secrets are written to SSM separately by
``scripts/put_secrets.py`` so a read-only synth/diff never touches them.
"""

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import aws_cdk as core
import boto3
from aws_cdk import (
    Duration,
    RemovalPolicy,
    Stack,
    Tags,
)
from aws_cdk import (
    aws_batch as batch,
)
from aws_cdk import (
    aws_bedrock as bedrock,
)
from aws_cdk import (
    aws_bedrockagentcore as agentcore,
)
from aws_cdk import (
    aws_budgets as budgets,
)
from aws_cdk import (
    aws_ce as ce,
)
from aws_cdk import (
    aws_cloudwatch as cloudwatch,
)
from aws_cdk import (
    aws_cloudwatch_actions as cw_actions,
)
from aws_cdk import (
    aws_ec2 as ec2,
)
from aws_cdk import (
    aws_ecs as ecs,
)
from aws_cdk import (
    aws_events as events,
)
from aws_cdk import (
    aws_events_targets as targets,
)
from aws_cdk import (
    aws_iam as iam,
)
from aws_cdk import (
    aws_kms as kms,
)
from aws_cdk import (
    aws_logs as logs,
)
from aws_cdk import (
    aws_sns as sns,
)
from aws_cdk import (
    aws_sns_subscriptions as subscriptions,
)
from aws_cdk import (
    aws_ssm as ssm,
)
from aws_cdk.aws_ecr_assets import DockerImageAsset, Platform
from constructs import Construct

sys.path.append(str(Path(__file__).parent.parent))
from dotenv import load_dotenv

from scholar_lens.adapters.agentcore.web_search import WEB_SEARCH_ID
from scholar_lens.adapters.aws.metrics import COST_METRIC_NAME, METRICS_NAMESPACE
from scholar_lens.adapters.aws.storage import get_account_id
from scholar_lens.cli import APP_REPORTED_EXIT_CODES
from scholar_lens.configs import Config
from scholar_lens.configs.config import CONFIG_PATH
from scholar_lens.domain.constants import (
    RUN_SECRETS,
    EmbeddingModelId,
    EnvVars,
    LanguageModelId,
    SSMParams,
)
from scholar_lens.domain.cost_allocation import ARTIFACT_KINDS, application_profile_name
from scholar_lens.domain.jobs import CANCEL_REASON, ssm_base
from scholar_lens.entrypoints.logs import get_default_logger

logger = get_default_logger()

# The single job definition runs every artifact kind; the CLI serialises a
# JobRequest into the ``request`` parameter (scholar_lens/adapters/aws/batch.py).
JOB_COMMAND = ["python3", "-m", "scholar_lens", "worker", "--request", "Ref::request"]

# Bedrock model vendors the app can invoke ("anthropic", "amazon", "cohere"),
# from the model registries: the job role may call only their models.
BEDROCK_VENDORS = sorted(
    {m.value.split(".")[0] for m in (*LanguageModelId, *EmbeddingModelId)}
)


def interpreter_name(project_name: str, stage: str) -> str:
    """The code interpreter's name: a letter first, then letters, digits and
    underscores, at most 48 characters."""
    name = re.sub(r"[^A-Za-z0-9_]", "_", f"{project_name}_{stage}_guide_code")
    if not name[0].isalpha():
        name = f"sl_{name}"
    return name[:48]


class PaperReviewStack(Stack):
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        project_name: str,
        stage: str = "dev",
        vpc_id: str | None = None,
        subnet_ids: list[str] | None = None,
        email_address: str | None = None,
        s3_bucket_name: str | None = None,
        s3_prefix: str = "",
        bedrock_region_name: str | None = None,
        environment_vars: dict[str, str] | None = None,
        cost_alarm_usd: float,
        monthly_budget_usd: float | None = None,
        web_search_region: str | None = None,
        source_revision: str = "unknown",
        **kwargs: Any,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        self.project_name = project_name
        self.stage = stage
        self.s3_bucket_name = s3_bucket_name
        self.s3_prefix = s3_prefix
        self.bedrock_region_name = bedrock_region_name
        self.cost_alarm_usd = cost_alarm_usd
        self.monthly_budget_usd = monthly_budget_usd
        self.email_address = email_address
        self.web_search_region = web_search_region
        self.source_revision = source_revision
        # Keep encryption keys and logs when a prod stack is deleted.
        self.removal_policy = (
            RemovalPolicy.RETAIN if stage == "prod" else RemovalPolicy.DESTROY
        )

        self._add_tags()
        self._configure_vpc(vpc_id, subnet_ids)
        self.security_group = self._create_security_group()

        self.topic = self._create_sns_topic(email_address)
        self.code_interpreter = self._create_code_interpreter()
        self.instance_role = self._create_instance_role()
        self.job_role = self._create_job_role()
        self.execution_role = self._create_execution_role()

        self.job_definition = self._create_job_definition(environment_vars or {})
        self.job_queue = self._create_job_queue()
        self._store_ssm_parameters()
        self._create_observability()
        self._create_budget()

    def _create_budget(self) -> None:
        """A monthly cost budget and a cost anomaly monitor over everything
        tagged with the project (``ProjectName``, a cost allocation tag):
        Bedrock calls of local runs too, which send no metric to the hourly
        alarm. The budget e-mails the configured address at 80% and 100% of
        actual spend and at a forecast over 100%; the monitor e-mails a daily
        digest of anomalies worth a day of the budget or more. Without an
        amount or an address there is neither."""
        if not (self.monthly_budget_usd and self.email_address):
            return
        subscriber = budgets.CfnBudget.SubscriberProperty(
            address=self.email_address, subscription_type="EMAIL"
        )
        budgets.CfnBudget(
            self,
            "MonthlyCostBudget",
            budget=budgets.CfnBudget.BudgetDataProperty(
                budget_name=self._get_resource_name("monthly-cost"),
                budget_type="COST",
                time_unit="MONTHLY",
                budget_limit=budgets.CfnBudget.SpendProperty(
                    amount=self.monthly_budget_usd, unit="USD"
                ),
                cost_filters={"TagKeyValue": [f"user:ProjectName${self.project_name}"]},
            ),
            notifications_with_subscribers=[
                budgets.CfnBudget.NotificationWithSubscribersProperty(
                    notification=budgets.CfnBudget.NotificationProperty(
                        notification_type=kind,
                        comparison_operator="GREATER_THAN",
                        threshold=threshold,
                        threshold_type="PERCENTAGE",
                    ),
                    subscribers=[subscriber],
                )
                for kind, threshold in (
                    ("ACTUAL", 80),
                    ("ACTUAL", 100),
                    ("FORECASTED", 100),
                )
            ],
        )
        monitor = ce.CfnAnomalyMonitor(
            self,
            "CostAnomalyMonitor",
            monitor_name=self._get_resource_name("cost-anomaly"),
            monitor_type="CUSTOM",
            monitor_specification=json.dumps(
                {"Tags": {"Key": "ProjectName", "Values": [self.project_name]}}
            ),
        )
        ce.CfnAnomalySubscription(
            self,
            "CostAnomalySubscription",
            subscription_name=self._get_resource_name("cost-anomaly"),
            frequency="DAILY",
            monitor_arn_list=[monitor.attr_monitor_arn],
            subscribers=[
                ce.CfnAnomalySubscription.SubscriberProperty(
                    type="EMAIL", address=self.email_address
                )
            ],
            threshold_expression=json.dumps(
                {
                    "Dimensions": {
                        "Key": "ANOMALY_TOTAL_IMPACT_ABSOLUTE",
                        "MatchOptions": ["GREATER_THAN_OR_EQUAL"],
                        "Values": [str(round(self.monthly_budget_usd / 30, 2))],
                    }
                }
            ),
        )

    def _get_resource_name(self, suffix: str) -> str:
        return f"{self.project_name}-{self.stage}-{suffix}"

    def _add_tags(self) -> None:
        for key, value in {
            "ProjectName": self.project_name,
            "Stage": self.stage,
            "CostCenter": self.project_name,
            "ManagedBy": "CDK",
        }.items():
            Tags.of(self).add(key, value)

    def _configure_vpc(self, vpc_id: str | None, subnet_ids: list[str] | None) -> None:
        if vpc_id and subnet_ids:
            self.vpc = ec2.Vpc.from_lookup(self, "BaseVPC", vpc_id=vpc_id)
            self.vpc_subnets = ec2.SubnetSelection(
                subnets=[
                    ec2.Subnet.from_subnet_id(self, f"Subnet{i}", sid)
                    for i, sid in enumerate(subnet_ids)
                ]
            )
            return
        vpc = ec2.Vpc(
            self,
            "BaseVPC",
            max_azs=2,
            nat_gateways=1,
            subnet_configuration=[
                ec2.SubnetConfiguration(
                    name="Public", subnet_type=ec2.SubnetType.PUBLIC, cidr_mask=24
                ),
                ec2.SubnetConfiguration(
                    name="Private",
                    subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS,
                    cidr_mask=24,
                ),
            ],
        )
        # S3 traffic (image layers from ECR, artifacts) bypasses the NAT gateway.
        vpc.add_gateway_endpoint(
            "S3Endpoint", service=ec2.GatewayVpcEndpointAwsService.S3
        )
        self.vpc = vpc
        self.vpc_subnets = ec2.SubnetSelection(
            subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS
        )

    def _create_security_group(self) -> ec2.SecurityGroup:
        # Jobs accept no connections; outbound is HTTPS only (AWS APIs, paper
        # sources, documentation sites).
        security_group = ec2.SecurityGroup(
            self,
            "PaperReviewSecurityGroup",
            vpc=self.vpc,
            allow_all_outbound=False,
            security_group_name=self._get_resource_name("paper-review"),
            # Changing the description replaces the group, and the fixed name
            # then collides with the old one: keep it as deployed.
            description="Security group for Paper Review (HTTPS egress only)",
        )
        security_group.add_egress_rule(
            peer=ec2.Peer.any_ipv4(),
            connection=ec2.Port.tcp(443),
            description="Allow outbound HTTPS to AWS APIs and paper sources",
        )
        return security_group

    def _aws_partition_arn(self, service: str, resource: str) -> str:
        return f"arn:{self.partition}:{service}:{self.region}:{self.account}:{resource}"

    def _web_search_statements(self) -> list[iam.PolicyStatement]:
        """AgentCore Web Search in its configured region: the AWS-managed
        tool only (none when the guide does not search with it)."""
        if not self.web_search_region:
            return []
        return [
            iam.PolicyStatement(
                sid="GuideWebSearch",
                actions=["bedrock-agentcore:InvokeWebSearch"],
                resources=[
                    f"arn:{self.partition}:bedrock-agentcore:"
                    f"{self.web_search_region}:aws:tool/{WEB_SEARCH_ID}"
                ],
            )
        ]

    def _alarm_source_condition(self) -> dict[str, dict[str, str]]:
        """Only this account's CloudWatch alarms (confused-deputy guard)."""
        return {
            "StringEquals": {"aws:SourceAccount": self.account},
            "ArnLike": {
                "aws:SourceArn": self._aws_partition_arn("cloudwatch", "alarm:*")
            },
        }

    def _bedrock_statements(self) -> list[iam.PolicyStatement]:
        bedrock_regions = {self.region}
        if self.bedrock_region_name:
            bedrock_regions.add(self.bedrock_region_name)
        # Cross-region inference profiles route a call to any member region,
        # and newer model ids are region-less, so the vendors' foundation
        # models are allowed in every region. Inference profiles are account
        # resources: pinned.
        bedrock_resources: list[str] = [
            f"arn:{self.partition}:bedrock:{region}::foundation-model/{vendor}.*"
            for region in ("", "*")
            for vendor in BEDROCK_VENDORS
        ]
        for region in sorted(bedrock_regions):
            bedrock_resources.append(
                f"arn:{self.partition}:bedrock:{region}:{self.account}:inference-profile/*"
            )
            # The per-kind profiles of BedrockProfilesStack (cost allocation).
            bedrock_resources.append(
                f"arn:{self.partition}:bedrock:{region}:{self.account}"
                ":application-inference-profile/*"
            )
        return [
            iam.PolicyStatement(
                sid="BedrockInvoke",
                actions=[
                    "bedrock:InvokeModel",
                    "bedrock:InvokeModelWithResponseStream",
                    "bedrock:CountTokens",
                ],
                resources=bedrock_resources,
            ),
            # List/describe actions have no resource-level ARNs.
            iam.PolicyStatement(
                sid="BedrockDiscovery",
                actions=[
                    "bedrock:ListInferenceProfiles",
                    "bedrock:GetInferenceProfile",
                ],
                resources=["*"],
                conditions={
                    "StringEquals": {"aws:RequestedRegion": sorted(bedrock_regions)}
                },
            ),
        ]

    def _s3_statements(self) -> list[iam.PolicyStatement]:
        if not self.s3_bucket_name:
            return []
        bucket_arn = f"arn:{self.partition}:s3:::{self.s3_bucket_name}"
        object_arn = (
            f"{bucket_arn}/{self.s3_prefix}/*" if self.s3_prefix else f"{bucket_arn}/*"
        )
        # Posts, figures, the translation guideline and the result
        # manifest (<prefix>/results/<job id>.json) all live under the prefix.
        return [
            iam.PolicyStatement(
                sid="S3ObjectAccess",
                actions=["s3:GetObject", "s3:PutObject"],
                resources=[object_arn],
            ),
            # ListBucket lets a missing object (the optional translation
            # guideline) read as 404, not 403. A GetObject carries no
            # s3:prefix key, so a prefix condition would not apply to that
            # check; the bucket is the project's own.
            iam.PolicyStatement(
                sid="S3ListBucket", actions=["s3:ListBucket"], resources=[bucket_arn]
            ),
        ]

    def _create_code_interpreter(self) -> agentcore.CfnCodeInterpreterCustom:
        """The sandbox a guide's examples run in (tech_guide.run_examples):
        public network so the docs' packages install from PyPI, and no
        execution role, so the code gets no AWS credentials. Idle, it costs
        nothing."""
        return agentcore.CfnCodeInterpreterCustom(
            self,
            "GuideCodeInterpreter",
            name=interpreter_name(self.project_name, self.stage),
            description="Runs Scholar Lens guide examples as a reader pastes them",
            network_configuration=agentcore.CfnCodeInterpreterCustom.CodeInterpreterNetworkConfigurationProperty(
                network_mode="PUBLIC"
            ),
        )

    def _create_job_policy_statements(self) -> list[iam.PolicyStatement]:
        """Least-privilege statements for the application running in-container."""
        statements = [*self._bedrock_statements(), *self._s3_statements()]
        statements += [
            iam.PolicyStatement(
                sid="SnsPublish",
                actions=["sns:Publish"],
                resources=[self.topic.topic_arn],
            ),
            # The topic is encrypted with a customer-managed key.
            iam.PolicyStatement(
                sid="SnsTopicKey",
                actions=["kms:GenerateDataKey", "kms:Decrypt"],
                resources=[self.topic_key.key_arn],
            ),
            # PutMetricData has no resource ARN; scope it to the app namespace.
            iam.PolicyStatement(
                sid="CloudWatchMetrics",
                actions=["cloudwatch:PutMetricData"],
                resources=["*"],
                conditions={
                    "StringEquals": {"cloudwatch:namespace": METRICS_NAMESPACE}
                },
            ),
            iam.PolicyStatement(
                sid="GuideCodeSessions",
                actions=[
                    "bedrock-agentcore:StartCodeInterpreterSession",
                    "bedrock-agentcore:InvokeCodeInterpreter",
                    "bedrock-agentcore:StopCodeInterpreterSession",
                ],
                resources=[self.code_interpreter.attr_code_interpreter_arn],
            ),
            *self._web_search_statements(),
            iam.PolicyStatement(
                sid="SsmReadSecrets",
                actions=["ssm:GetParameter", "ssm:GetParameters"],
                resources=[
                    self._aws_partition_arn(
                        "ssm",
                        f"parameter{ssm_base(self.project_name, self.stage)}/{param.value}",
                    )
                    for param in RUN_SECRETS
                ],
            ),
        ]
        return statements

    def _create_job_role(self) -> iam.Role:
        role = iam.Role(
            self,
            "PaperReviewJobRole",
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
            description="Application (task) role for Scholar Lens containers",
            role_name=self._get_resource_name("paper-review-job"),
        )
        for statement in self._create_job_policy_statements():
            role.add_to_policy(statement)
        return role

    def _create_execution_role(self) -> iam.Role:
        # Pull the image and write logs only: the image asset and the log
        # driver grant exactly that on their own repository and log group.
        return iam.Role(
            self,
            "PaperReviewExecutionRole",
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
            description="ECS execution role for Scholar Lens (image pull + logs)",
            role_name=self._get_resource_name("paper-review-exec"),
        )

    def _create_instance_role(self) -> iam.Role:
        return iam.Role(
            self,
            "PaperReviewInstanceRole",
            assumed_by=iam.ServicePrincipal("ec2.amazonaws.com"),
            description="EC2 instance role for the Scholar Lens Batch compute env",
            role_name=self._get_resource_name("paper-review-instance"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name(
                    "service-role/AmazonEC2ContainerServiceforEC2Role"
                )
            ],
        )

    def _create_sns_topic(self, email_address: str | None) -> sns.Topic:
        topic_key = kms.Key(
            self,
            "PaperReviewTopicKey",
            description="KMS key for Scholar Lens SNS notifications",
            enable_key_rotation=True,
            removal_policy=self.removal_policy,
            alias=self._get_resource_name("paper-review-sns"),
        )
        self.topic_key = topic_key
        # CloudWatch alarm actions need the key (EventBridge targets grant it
        # themselves).
        topic_key.grant_encrypt_decrypt(
            iam.ServicePrincipal(
                "cloudwatch.amazonaws.com",
                conditions=self._alarm_source_condition(),
            )
        )
        topic = sns.Topic(
            self,
            "PaperReviewTopic",
            topic_name=self._get_resource_name("paper-review"),
            display_name="Scholar Lens Notifications",
            master_key=topic_key,
            enforce_ssl=True,
        )
        # enforce_ssl creates an explicit topic policy, which replaces the
        # default account-wide publish permission; alarms need their own grant.
        topic.add_to_resource_policy(
            iam.PolicyStatement(
                sid="AllowCloudWatchAlarms",
                principals=[iam.ServicePrincipal("cloudwatch.amazonaws.com")],
                actions=["sns:Publish"],
                resources=[topic.topic_arn],
                conditions=self._alarm_source_condition(),
            )
        )
        if email_address:
            topic.add_subscription(subscriptions.EmailSubscription(email_address))
        return topic

    def _create_job_definition(
        self, env_vars: dict[str, str]
    ) -> batch.EcsJobDefinition:
        image_asset = DockerImageAsset(
            self,
            "PaperReviewImage",
            directory=str(Path(__file__).parent.parent),
            file="Dockerfile",
            platform=Platform.LINUX_AMD64,
            # .dockerignore is an allowlist: only the files the build needs.
            ignore_mode=core.IgnoreMode.DOCKER,
            build_args={"SOURCE_REVISION": self.source_revision},
        )
        self.log_group = logs.LogGroup(
            self,
            "WorkerLogGroup",
            log_group_name=f"/aws/batch/{self._get_resource_name('worker')}",
            retention=logs.RetentionDays.ONE_MONTH,
            removal_policy=self.removal_policy,
        )
        container = batch.EcsEc2ContainerDefinition(
            self,
            "WorkerContainerDef",
            image=ecs.ContainerImage.from_docker_image_asset(image_asset),
            job_role=self.job_role,
            execution_role=self.execution_role,
            # PDF parsing and the in-memory code index are memory-hungry.
            cpu=2,
            memory=core.Size.mebibytes(8192),
            command=JOB_COMMAND,
            environment={
                EnvVars.TOPIC_ARN.value: self.topic.topic_arn,
                EnvVars.CODE_INTERPRETER_ID.value: (
                    self.code_interpreter.attr_code_interpreter_id
                ),
                EnvVars.LOG_LEVEL.value: "INFO",
                # The image's own value, on the job definition too, so the
                # deployed revision is readable without pulling the image
                # (scripts/deployed_revision.py).
                EnvVars.REVISION.value: self.source_revision,
                # The revision leaves out the gitignored config the image bakes
                # in; its digest tells a config-only deploy apart.
                EnvVars.CONFIG_DIGEST.value: config_digest(CONFIG_PATH),
                **env_vars,
            },
            logging=ecs.LogDrivers.aws_logs(
                stream_prefix=f"{self.project_name}-{self.stage}",
                log_group=self.log_group,
            ),
        )
        return batch.EcsJobDefinition(
            self,
            "WorkerJobDefinition",
            container=container,
            job_definition_name=self._get_resource_name("worker"),
            timeout=Duration.hours(3),
            # Re-run only when the host went away; an application failure
            # (non-zero exit) is final, since a rerun repeats the Bedrock spend.
            retry_attempts=3,
            retry_strategies=[
                # Matches "Host EC2*" status reasons: the instance terminated.
                batch.RetryStrategy.of(
                    batch.Action.RETRY, batch.Reason.SPOT_INSTANCE_RECLAIMED
                ),
                batch.RetryStrategy.of(
                    batch.Action.EXIT, batch.Reason.custom(on_reason="*")
                ),
            ],
        )

    def _launch_template(self) -> ec2.LaunchTemplate:
        # IMDSv2 with hop limit 1: containers (bridge network) cannot reach the
        # instance role; they use the job role via the ECS credentials endpoint.
        # The root volume (where images, containers and job scratch live) is
        # encrypted with the AWS-managed EBS key, at the ECS-optimized AMI's own
        # device name and 30 GiB default size.
        return ec2.LaunchTemplate(
            self,
            "ComputeLaunchTemplate",
            launch_template_name=self._get_resource_name("compute"),
            require_imdsv2=True,
            http_put_response_hop_limit=1,
            block_devices=[
                ec2.BlockDevice(
                    device_name="/dev/xvda",
                    volume=ec2.BlockDeviceVolume.ebs(
                        30,
                        encrypted=True,
                        volume_type=ec2.EbsDeviceVolumeType.GP3,
                        delete_on_termination=True,
                    ),
                )
            ],
        )

    def _create_job_queue(self) -> batch.JobQueue:
        job_queue = batch.JobQueue(
            self,
            "PaperReviewJobQueue",
            job_queue_name=self._get_resource_name("paper-review"),
            priority=1,
            compute_environments=[],
            # A job that can never start would wait in RUNNABLE unnoticed:
            # cancel it, so the failure rule below sends its alert. A job
            # waiting for the running ones is normal queueing (no reason here)
            # and is left alone. Cancelled: no instance capacity for an hour;
            # a job no instance type fits; a job needing more vCPU than the
            # environment's cap.
            job_state_time_limit_actions=[
                batch.JobStateTimeLimitAction(
                    max_time=Duration.minutes(60),
                    reason=batch.JobStateTimeLimitActionsReason.INSUFFICIENT_INSTANCE_CAPACITY,
                ),
                batch.JobStateTimeLimitAction(
                    max_time=Duration.minutes(10),
                    reason=batch.JobStateTimeLimitActionsReason.JOB_RESOURCE_REQUIREMENT,
                ),
                batch.JobStateTimeLimitAction(
                    max_time=Duration.minutes(10),
                    reason=batch.JobStateTimeLimitActionsReason.COMPUTE_ENVIRONMENT_MAX_RESOURCE,
                ),
            ],
        )
        launch_template = self._launch_template()
        # Explicit kwargs (not a **dict splat) keep mypy checking these calls.
        ondemand_env = batch.ManagedEc2EcsComputeEnvironment(
            self,
            "PaperReviewOnDemandComputeEnv",
            allocation_strategy=batch.AllocationStrategy.BEST_FIT_PROGRESSIVE,
            compute_environment_name=self._get_resource_name("paper-review-ondemand"),
            maxv_cpus=4,
            instance_role=self.instance_role,
            # Instance types default to Batch's "optimal" bundle.
            launch_template=launch_template,
            vpc=self.vpc,
            security_groups=[self.security_group],
            vpc_subnets=self.vpc_subnets,
            # Pick up the latest ECS-optimized AMI on each infrastructure
            # update instead of pinning the one current at creation.
            update_to_latest_image_version=True,
        )
        # Pin the template version: with the implicit $Default, Batch re-reads
        # the template only on an infrastructure update, which a template-only
        # change never triggers. A new version now updates the environment in
        # place (ReplaceComputeEnvironment is false), not the queue.
        cfn_env = ondemand_env.node.default_child
        if not isinstance(cfn_env, batch.CfnComputeEnvironment):
            raise TypeError("Expected the L1 compute environment under the L2.")
        cfn_env.add_property_override(
            "ComputeResources.LaunchTemplate.Version",
            launch_template.latest_version_number,
        )
        # On-demand only: a spot reclaim re-runs the whole job and repeats its
        # Bedrock spend, which costs far more than the EC2 it saves.
        job_queue.add_compute_environment(ondemand_env, 1)
        return job_queue

    def _store_ssm_parameters(self) -> None:
        """Queue and job-definition names, read by ``scholar-lens --remote``."""
        for param, value, description in (
            (
                SSMParams.BATCH_JOB_QUEUE,
                self.job_queue.job_queue_name,
                "AWS Batch job queue for Scholar Lens",
            ),
            (
                SSMParams.BATCH_JOB_DEFINITION,
                self.job_definition.job_definition_name,
                "AWS Batch job definition for Scholar Lens (all artifact kinds)",
            ),
        ):
            ssm.StringParameter(
                self,
                f"SsmParam{param.name}",
                parameter_name=f"{ssm_base(self.project_name, self.stage)}/{param.value}",
                string_value=value,
                description=description,
                tier=ssm.ParameterTier.STANDARD,
            )

    def _create_observability(self) -> None:
        """Failure and cost alarms to the (email-subscribed) SNS topic.

        The worker notifies on success and failure itself and then exits 10
        (failed) or 11 (rejected); see ``APP_REPORTED_EXIT_CODES``. The rule
        below covers every other terminal failure: a timeout or interruption
        (SIGTERM, exit 143), an OOM kill or native crash, a Python crash or
        argument error before the worker ran (1, 2), a lost host (no exit
        code), or a worker that could not send its own notification (4).
        """
        sns_action = cw_actions.SnsAction(self.topic)
        failed_rule = events.Rule(
            self,
            "BatchJobFailedRule",
            rule_name=self._get_resource_name("batch-failed"),
            description="Notify on Scholar Lens Batch jobs that died abnormally.",
            event_pattern=events.EventPattern(
                source=["aws.batch"],
                detail_type=["Batch Job State Change"],
                detail={
                    "status": ["FAILED"],
                    "jobQueue": [self.job_queue.job_queue_arn],
                    # A job the user stopped (scholar-lens cancel) is no alarm;
                    # a FAILED event without a reason still is (the values of
                    # a field's list are alternatives).
                    "statusReason": [
                        {"anything-but": {"prefix": CANCEL_REASON}},
                        {"exists": False},
                    ],
                    "$or": [
                        {
                            "container": {
                                "exitCode": [
                                    {"anything-but": list(APP_REPORTED_EXIT_CODES)}
                                ]
                            }
                        },
                        {"container": {"exitCode": [{"exists": False}]}},
                    ],
                },
            ),
            targets=[
                targets.SnsTopic(
                    self.topic,
                    message=events.RuleTargetInput.from_text(
                        "Scholar Lens Batch job FAILED: "
                        f"{events.EventField.from_path('$.detail.jobName')} "
                        f"(id {events.EventField.from_path('$.detail.jobId')})\n"
                        f"Reason: {events.EventField.from_path('$.detail.statusReason')}"
                    ),
                )
            ],
        )
        # The target's generated grant lets any EventBridge rule publish; only
        # this rule may (confused-deputy guard).
        self.topic.add_to_resource_policy(
            iam.PolicyStatement(
                sid="OnlyTheFailureRule",
                effect=iam.Effect.DENY,
                principals=[iam.ServicePrincipal("events.amazonaws.com")],
                actions=["sns:Publish"],
                resources=[self.topic.topic_arn],
                conditions={"ArnNotEquals": {"aws:SourceArn": failed_rule.rule_arn}},
            )
        )

        # A failure notification the rule could not deliver (e.g. a topic or
        # key policy change) would otherwise be lost silently.
        cloudwatch.Alarm(
            self,
            "FailureRuleDeliveryAlarm",
            alarm_name=self._get_resource_name("batch-failed-delivery"),
            metric=cloudwatch.Metric(
                namespace="AWS/Events",
                metric_name="FailedInvocations",
                dimensions_map={"RuleName": failed_rule.rule_name},
                statistic="Sum",
                period=Duration.minutes(5),
            ),
            threshold=0,
            evaluation_periods=1,
            comparison_operator=cloudwatch.ComparisonOperator.GREATER_THAN_THRESHOLD,
            treat_missing_data=cloudwatch.TreatMissingData.NOT_BREACHING,
        ).add_alarm_action(sns_action)

        # The app emits EstimatedCostUSD both per Mode and dimensionless; an
        # alarm can watch only one series, so it uses the dimensionless total.
        cost_alarm = cloudwatch.Alarm(
            self,
            "EstimatedCostAlarm",
            alarm_name=self._get_resource_name("estimated-cost"),
            metric=cloudwatch.Metric(
                namespace=METRICS_NAMESPACE,
                metric_name=COST_METRIC_NAME,
                statistic="Sum",
                period=Duration.hours(1),
            ),
            threshold=self.cost_alarm_usd,
            evaluation_periods=1,
            comparison_operator=cloudwatch.ComparisonOperator.GREATER_THAN_THRESHOLD,
            treat_missing_data=cloudwatch.TreatMissingData.NOT_BREACHING,
        )
        cost_alarm.add_alarm_action(sns_action)


class BedrockProfilesStack(Stack):
    """One application inference profile per artifact kind and model, in
    the Bedrock region, tagged like the main stack plus ``Kind``: Cost
    Explorer then splits Bedrock spend by kind (the app finds a profile by
    :func:`application_profile_name`; without one it calls the system
    profile, untagged)."""

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        project_name: str,
        stage: str,
        system_profile_ids: list[str],
        **kwargs: Any,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)
        for key, value in {
            "ProjectName": project_name,
            "Stage": stage,
            "CostCenter": project_name,
            "ManagedBy": "CDK",
        }.items():
            Tags.of(self).add(key, value)
        for kind in ARTIFACT_KINDS:
            for system_id in system_profile_ids:
                name = application_profile_name(project_name, stage, kind, system_id)
                profile = bedrock.CfnApplicationInferenceProfile(
                    self,
                    name,
                    inference_profile_name=name,
                    description=f"{project_name} {stage}: {kind} calls to {system_id}",
                    model_source=bedrock.CfnApplicationInferenceProfile.InferenceProfileModelSourceProperty(
                        copy_from=(
                            f"arn:{self.partition}:bedrock:{self.region}:{self.account}"
                            f":inference-profile/{system_id}"
                        )
                    ),
                )
                Tags.of(profile).add("Kind", kind)


def config_digest(path: Path) -> str:
    """The first 12 hex digits of the sha256 of the config file the image
    bakes in ("none" without one: the image runs on the defaults)."""
    if not path.exists():
        return "none"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def web_search_region(config: Config) -> str | None:
    """The region the guide's AgentCore Web Search calls go to (None: the
    guide does not search with it)."""
    guide = config.tech_guide
    return guide.web_search_region if "agentcore" in guide.web_search else None


def cost_alarm_usd(config: Config) -> float:
    """The hourly cost alarm's threshold: two runs at the largest per-run
    ceiling in one hour (one run up to its own ceiling is expected spend);
    $120 when no ceiling is set."""
    ceilings = [
        c
        for c in (
            config.explanation.max_cost_usd,
            config.summary.max_cost_usd,
            config.tech_guide.max_cost_usd,
            config.survey.write_max_cost_usd,
        )
        if c is not None
    ]
    return 2 * max(ceilings) if ceilings else 120.0


def configured_system_profiles(config: Config) -> list[str]:
    """The global cross-region profile of every language model the config
    names (the app resolves a model to its global profile first)."""
    found: set[str] = set()

    def walk(value: Any) -> None:
        if isinstance(value, LanguageModelId):
            found.add(f"global.{value.value}")
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif hasattr(value, "__dict__") and hasattr(type(value), "model_fields"):
            for name in type(value).model_fields:
                walk(getattr(value, name))

    walk(config)
    return sorted(found)


def deploy_session(config: Config) -> boto3.Session:
    """Session for the target account: the configured profile, else
    ``AWS_PROFILE_NAME``, else the default credential chain."""
    profile_name = config.resources.profile_name or os.getenv(
        EnvVars.AWS_PROFILE_NAME.value
    )
    return boto3.Session(
        region_name=config.resources.default_region_name, profile_name=profile_name
    )


def deploy_config() -> Config:
    """The config the image bakes in (``CONFIG_PATH``), never an evaluation
    run's override (``SCHOLAR_LENS_CONFIG``): the stack's IAM scope and the
    secrets' SSM path must be the jobs'. Loads ``.env`` first."""
    load_dotenv()
    return Config.from_yaml(CONFIG_PATH) if CONFIG_PATH.exists() else Config()


def check_deployable(config_path: Path, config: Config) -> None:
    """The image bakes in ``config.yaml`` and every job needs the bucket, so a
    deploy without either would yield jobs that all fail."""
    if not config_path.exists():
        raise SystemExit(
            f"{config_path} is missing; copy config-template.yaml and fill it in."
        )
    if not config.resources.s3_bucket_name:
        raise SystemExit("resources.s3_bucket_name must name an existing S3 bucket.")


# What the image is built from (the .dockerignore allowlist): a change here
# that is not committed would ship without review.
IMAGE_SOURCES = (
    "Dockerfile",
    ".dockerignore",
    "pyproject.toml",
    "poetry.lock",
    "assets/post_conventions.yml",
    "scholar_lens",
)
# Set to deploy a checkout with uncommitted image sources anyway (the image
# then says so in its revision).
ALLOW_DIRTY_ENV = "SCHOLAR_LENS_ALLOW_DIRTY_DEPLOY"


def _git(repo: Path, *args: str, timeout: float = 30) -> str:
    try:
        done = subprocess.run(
            ["git", *args],
            cwd=repo,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
            # Never wait at a credential or passphrase prompt.
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        )
    except subprocess.TimeoutExpired as e:
        raise SystemExit(f"git {' '.join(args)} timed out after {timeout:g} s") from e
    if done.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed: {done.stderr.strip()}")
    return done.stdout.strip()


def source_revision(repo: Path, stage: str) -> str:
    """The last commit that changed the image sources (a commit outside them
    keeps the image, so no rebuild and no new job definition). A shallow
    clone is refused (its boundary commit would be the label). A checkout
    whose image sources differ from HEAD (tracked changes or new files; the
    gitignored config.yaml is not one) is refused unless
    ``ALLOW_DIRTY_ENV`` is set, and then the revision ends in "+dirty". Every
    cdk command runs this, ``cdk diff`` included. A prod deploy also needs
    HEAD to be the tip of the remote's default branch (its HEAD, read with
    ``git ls-remote``, not a local ref that may lag)."""
    if _git(repo, "rev-parse", "--is-shallow-repository") == "true":
        # The shallow boundary looks like it added every file: a wrong label.
        raise SystemExit("Deploy from a full clone (`git fetch --unshallow`).")
    revision = _git(
        repo, "log", "-1", "--format=%h", "--abbrev=12", "--", *IMAGE_SOURCES
    )
    if not revision:
        raise SystemExit("No commit holds the image sources; commit them first.")
    changed = _git(repo, "status", "--porcelain", "--", *IMAGE_SOURCES)
    if changed:
        if os.getenv(ALLOW_DIRTY_ENV) != "1":
            raise SystemExit(
                "Uncommitted changes would ship in the image:\n"
                f"{changed}\nCommit them, or set {ALLOW_DIRTY_ENV}=1 to deploy "
                "them anyway."
            )
        logger.warning("Deploying uncommitted image sources:\n%s", changed)
        revision += "+dirty"
    if stage == "prod":
        head = _git(repo, "rev-parse", "HEAD")
        # Needs network access to origin: a local ref may lag the remote.
        # "ref: refs/heads/<branch>\tHEAD", then "<sha>\tHEAD".
        lines = _git(repo, "ls-remote", "--symref", "origin", "HEAD").splitlines()
        branch = next(
            (
                line.split()[1].removeprefix("refs/heads/")
                for line in lines
                if line.startswith("ref: ")
            ),
            "",
        )
        tip = next(
            (line.split()[0] for line in lines if not line.startswith("ref: ")), ""
        )
        dirty = revision.endswith("+dirty")
        if not tip or head != tip or dirty:
            state = " with uncommitted changes" if dirty else ""
            raise SystemExit(
                "A prod deploy ships the remote's default branch "
                f"({branch or 'unknown'} at {tip[:12] or 'none'}); "
                f"HEAD is {head[:12]}{state}."
            )
    return revision


def main() -> None:
    try:
        config = deploy_config()
        check_deployable(CONFIG_PATH, config)
        resources = config.resources
        logger.info(
            "Synthesizing infrastructure for '%s' (%s stage)",
            resources.project_name,
            resources.stage,
        )
        account_id = get_account_id(deploy_session(config))
        env_vars = {
            # Tracing sends prompts (paper and blog text) to LangSmith: Batch
            # traces only when the deployer opts in for the stack explicitly,
            # never because tracing is on in the deploying shell.
            EnvVars.LANGCHAIN_TRACING_V2.value: (
                "true" if os.getenv("SCHOLAR_LENS_BATCH_TRACING") == "true" else "false"
            ),
            EnvVars.LANGCHAIN_ENDPOINT.value: os.getenv(
                EnvVars.LANGCHAIN_ENDPOINT.value, ""
            ),
            EnvVars.LANGCHAIN_PROJECT.value: resources.project_name,
        }
        app = core.App()
        PaperReviewStack(
            app,
            f"PaperReview{resources.stage.capitalize()}Stack",
            project_name=resources.project_name,
            stage=resources.stage,
            vpc_id=resources.vpc_id,
            subnet_ids=resources.subnet_ids,
            email_address=(
                str(resources.email_address) if resources.email_address else None
            ),
            s3_bucket_name=resources.s3_bucket_name,
            s3_prefix=resources.s3_prefix,
            bedrock_region_name=resources.bedrock_region_name,
            environment_vars=env_vars,
            cost_alarm_usd=cost_alarm_usd(config),
            monthly_budget_usd=resources.monthly_budget_usd,
            web_search_region=web_search_region(config),
            source_revision=source_revision(
                Path(__file__).parent.parent, resources.stage
            ),
            env=core.Environment(
                account=account_id, region=resources.default_region_name
            ),
        )
        if resources.bedrock_region_name:
            BedrockProfilesStack(
                app,
                f"ScholarLensBedrockProfiles{resources.stage.capitalize()}Stack",
                project_name=resources.project_name,
                stage=resources.stage,
                system_profile_ids=configured_system_profiles(config),
                env=core.Environment(
                    account=account_id, region=resources.bedrock_region_name
                ),
            )
        app.synth()
    except Exception as e:
        logger.error("Error occurred: %s", e, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
