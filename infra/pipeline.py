"""The automated retraining pipeline: a datasets bucket whose uploads start a
run, three Cloud Run Jobs (preprocess, train, validate-and-publish), the
Cloud Workflow that runs them in order, and who may start it.

    upload <dataset>/<version>.tar.gz ──Eventarc──┐
    GitHub Actions (training code changed) ───────┼──> workflow "retrain"
                                                   │      preprocess -> train -> publish
    gcloud workflows run retrain (by hand) ────────┘

The jobs run model/pipeline.py from the training image. Their image is set
by whoever ships new training code (GitHub Actions, `gcloud run jobs update`),
so Pulumi creates each job with `trainImage` and then ignores the image.
Each bucket is mounted into the containers, so the steps only see paths.
"""

from dataclasses import dataclass
from pathlib import Path

import pulumi
import pulumi_gcp as gcp

from foundation import Foundation

WORKFLOW_SOURCE = Path(__file__).parent / "workflows" / "retrain.yaml"
COMMAND = ["uv", "run", "--frozen", "pipeline.py"]

# Mount points; model/pipeline.py uses these as its defaults.
DATASETS_MOUNT = "/mnt/datasets"
DATA_MOUNT = "/mnt/data"
RESULTS_MOUNT = "/mnt/results"
MODELS_MOUNT = "/mnt/models"


@dataclass
class Pipeline:
    datasets_bucket: gcp.storage.Bucket
    workflow: gcp.workflows.Workflow
    retrainer_sa: gcp.serviceaccount.Account


@dataclass(frozen=True)
class Mount:
    bucket: pulumi.Input[str]
    path: str
    read_only: bool


def _member(sa: gcp.serviceaccount.Account) -> pulumi.Output[str]:
    return sa.email.apply(lambda email: f"serviceAccount:{email}")


def _job(
    name: str,
    *,
    region: str,
    image: str,
    sa: gcp.serviceaccount.Account,
    cpu: str,
    memory: str,
    timeout_s: int,
    mounts: dict[str, Mount],
    env: dict[str, pulumi.Input[str]],
    depends_on: list[pulumi.Resource],
) -> gcp.cloudrunv2.Job:
    return gcp.cloudrunv2.Job(
        name,
        name=name,
        location=region,
        deletion_protection=False,
        template=gcp.cloudrunv2.JobTemplateArgs(
            task_count=1,
            template=gcp.cloudrunv2.JobTemplateTemplateArgs(
                service_account=sa.email,
                timeout=f"{timeout_s}s",
                max_retries=0,
                # Bucket mounts (Cloud Storage FUSE) need the second generation.
                execution_environment="EXECUTION_ENVIRONMENT_GEN2",
                containers=[
                    gcp.cloudrunv2.JobTemplateTemplateContainerArgs(
                        image=image,
                        commands=COMMAND,
                        args=["--help"],
                        envs=[
                            gcp.cloudrunv2.JobTemplateTemplateContainerEnvArgs(
                                name=key, value=value
                            )
                            for key, value in env.items()
                        ],
                        resources=gcp.cloudrunv2.JobTemplateTemplateContainerResourcesArgs(
                            limits={"cpu": cpu, "memory": memory}
                        ),
                        volume_mounts=[
                            gcp.cloudrunv2.JobTemplateTemplateContainerVolumeMountArgs(
                                name=volume, mount_path=mount.path
                            )
                            for volume, mount in mounts.items()
                        ],
                    )
                ],
                volumes=[
                    gcp.cloudrunv2.JobTemplateTemplateVolumeArgs(
                        name=volume,
                        gcs=gcp.cloudrunv2.JobTemplateTemplateVolumeGcsArgs(
                            bucket=mount.bucket, read_only=mount.read_only
                        ),
                    )
                    for volume, mount in mounts.items()
                ],
            ),
        ),
        opts=pulumi.ResourceOptions(
            depends_on=depends_on,
            # Deploying new training code changes these; that is not drift.
            ignore_changes=[
                "template.template.containers[0].image",
                "client",
                "clientVersion",
            ],
        ),
    )


def build(
    project: str,
    region: str,
    base: Foundation,
    github_pool: gcp.iam.WorkloadIdentityPool,
    repo_id: str,
    train_image: str,
    train_cpu: str,
    train_memory: str,
) -> Pipeline:
    after_apis = pulumi.ResourceOptions(depends_on=base.apis)

    # A dataset version is one archive here, so one upload is one event and
    # one run. Private, like all of the raw data (GazeCapture's license).
    datasets_bucket = gcp.storage.Bucket(
        "datasets",
        name=f"{project}-gaze-datasets",
        location=region.upper(),
        storage_class="STANDARD",
        uniform_bucket_level_access=True,
        public_access_prevention="enforced",
        opts=pulumi.ResourceOptions(protect=True).merge(after_apis),
    )

    train, publish = base.train_sa, base.publish_sa
    extra_grants = [
        ("train-datasets", datasets_bucket.name, "roles/storage.objectViewer", train),
        # Reads production.json to warm-start from the production model.
        ("train-models", base.models_bucket.name, "roles/storage.objectViewer", train),
        # Writes validation.json into the run, including for rejected runs.
        ("publish-results-write", base.results_bucket.name, "roles/storage.objectAdmin", publish),
    ]
    for name, bucket, role, sa in extra_grants:
        gcp.storage.BucketIAMMember(name, bucket=bucket, role=role, member=_member(sa))

    datasets = Mount(datasets_bucket.name, DATASETS_MOUNT, read_only=True)
    models_url = base.models_bucket.name.apply(
        lambda b: f"https://storage.googleapis.com/{b}/models"
    )
    jobs = [
        _job(
            "gaze-preprocess",
            region=region,
            image=train_image,
            sa=train,
            cpu="8",
            memory="32Gi",  # /tmp is in memory: the unpacked archive and the cache
            timeout_s=6 * 3600,
            mounts={
                "datasets": datasets,
                "data": Mount(base.data_bucket, DATA_MOUNT, read_only=False),
            },
            env={},
            depends_on=base.apis,
        ),
        _job(
            "gaze-train",
            region=region,
            image=train_image,
            sa=train,
            cpu=train_cpu,
            memory=train_memory,
            timeout_s=24 * 3600,
            mounts={
                "datasets": datasets,
                "data": Mount(base.data_bucket, DATA_MOUNT, read_only=True),
                "results": Mount(base.results_bucket.name, RESULTS_MOUNT, read_only=False),
                "models": Mount(base.models_bucket.name, MODELS_MOUNT, read_only=True),
            },
            env={},
            depends_on=base.apis,
        ),
        _job(
            "gaze-publish",
            region=region,
            image=train_image,
            sa=publish,
            cpu="4",
            memory="16Gi",
            timeout_s=2 * 3600,
            mounts={
                "data": Mount(base.data_bucket, DATA_MOUNT, read_only=True),
                "results": Mount(base.results_bucket.name, RESULTS_MOUNT, read_only=False),
                "models": Mount(base.models_bucket.name, MODELS_MOUNT, read_only=False),
            },
            env={"MODELS_PUBLIC_URL": models_url},
            depends_on=base.apis,
        ),
    ]

    # The workflow's identity: runs the jobs, reads the verdict, and is what
    # Eventarc starts it as.
    pipeline_sa = gcp.serviceaccount.Account(
        "pipeline-sa",
        account_id="gaze-pipeline",
        display_name="Gaze retrain workflow",
        opts=after_apis,
    )
    pipeline_member = _member(pipeline_sa)
    for job in jobs:
        gcp.cloudrunv2.JobIamMember(
            f"pipeline-runs-{job._name}",
            name=job.name,
            location=region,
            role="roles/run.developer",  # run with per-run arguments
            member=pipeline_member,
        )
    for role in (
        "roles/workflows.invoker",  # Eventarc starts the workflow as this account
        "roles/workflows.viewer",  # sees other active runs, to run one at a time
        "roles/eventarc.eventReceiver",
        "roles/logging.logWriter",
        # Read-only; starting a job returns an operation that is polled at
        # project level, which the job-level grant above does not cover.
        "roles/run.viewer",
    ):
        gcp.projects.IAMMember(
            f"pipeline-{role.split('/')[1].replace('.', '-')}",
            project=project,
            role=role,
            member=pipeline_member,
        )
    gcp.storage.BucketIAMMember(
        "pipeline-results-read",
        bucket=base.results_bucket.name,
        role="roles/storage.objectViewer",
        member=pipeline_member,
    )
    for sa in (train, publish):
        # Running a job with overrides acts as the job's service account.
        gcp.serviceaccount.IAMMember(
            f"pipeline-acts-as-{sa._name}",
            service_account_id=sa.name,
            role="roles/iam.serviceAccountUser",
            member=pipeline_member,
        )

    # A newly enabled Workflows API has no service agent until something asks
    # for one, and creating a workflow before it exists fails.
    workflows_agent = gcp.projects.ServiceIdentity(
        "workflows-agent",
        project=project,
        service="workflows.googleapis.com",
        opts=after_apis,
    )
    workflow = gcp.workflows.Workflow(
        "retrain",
        name="retrain",
        region=region,
        description="Retrain, validate and publish the gaze model",
        service_account=pipeline_sa.id,
        source_contents=WORKFLOW_SOURCE.read_text(encoding="utf-8"),
        call_log_level="LOG_ERRORS_ONLY",
        deletion_protection=False,
        opts=pulumi.ResourceOptions(depends_on=[workflows_agent, *base.apis]),
    )

    # Cloud Storage publishes its events through Pub/Sub as its own agent.
    storage_agent = gcp.storage.get_project_service_account(project=project)
    storage_events = gcp.projects.IAMMember(
        "storage-agent-pubsub",
        project=project,
        role="roles/pubsub.publisher",
        member=f"serviceAccount:{storage_agent.email_address}",
    )
    # Same as Workflows: Eventarc's agent appears on first use. Its role can
    # take a few minutes to propagate, so a first `pulumi up` on a new project
    # may need a second run for the trigger.
    eventarc_agent = gcp.projects.ServiceIdentity(
        "eventarc-agent",
        project=project,
        service="eventarc.googleapis.com",
        opts=after_apis,
    )
    gcp.eventarc.Trigger(
        "dataset-uploaded",
        name="dataset-uploaded",
        location=region,
        matching_criterias=[
            gcp.eventarc.TriggerMatchingCriteriaArgs(
                attribute="type", value="google.cloud.storage.object.v1.finalized"
            ),
            gcp.eventarc.TriggerMatchingCriteriaArgs(
                attribute="bucket", value=datasets_bucket.name
            ),
        ],
        destination=gcp.eventarc.TriggerDestinationArgs(workflow=workflow.id),
        service_account=pipeline_sa.email,
        opts=pulumi.ResourceOptions(depends_on=[storage_events, eventarc_agent, *base.apis]),
    )

    # GitHub Actions, after training code changes on master: push the training
    # image, point the jobs at it, start the workflow. Same keyless login as CD.
    retrainer = gcp.serviceaccount.Account(
        "retrainer-sa",
        account_id="gaze-retrainer",
        display_name="GitHub Actions retrain trigger",
        opts=after_apis,
    )
    retrainer_member = _member(retrainer)
    gcp.artifactregistry.RepositoryIamMember(
        "retrainer-registry-writer",
        project=project,
        location=region,
        repository=base.registry.repository_id,
        role="roles/artifactregistry.writer",
        member=retrainer_member,
    )
    for job in jobs:
        gcp.cloudrunv2.JobIamMember(
            f"retrainer-updates-{job._name}",
            name=job.name,
            location=region,
            role="roles/run.developer",
            member=retrainer_member,
        )
    for sa in (train, publish):
        gcp.serviceaccount.IAMMember(
            f"retrainer-acts-as-{sa._name}",
            service_account_id=sa.name,
            role="roles/iam.serviceAccountUser",
            member=retrainer_member,
        )
    for role in (
        "roles/workflows.invoker",
        "roles/run.viewer",  # `gcloud run jobs update` waits on its operation
    ):
        gcp.projects.IAMMember(
            f"retrainer-{role.split('/')[1].replace('.', '-')}",
            project=project,
            role=role,
            member=retrainer_member,
        )
    gcp.serviceaccount.IAMMember(
        "retrainer-github-impersonation",
        service_account_id=retrainer.name,
        role="roles/iam.workloadIdentityUser",
        member=github_pool.name.apply(
            lambda name: (
                f"principalSet://iam.googleapis.com/{name}/attribute.repository_id/{repo_id}"
            )
        ),
    )

    return Pipeline(datasets_bucket=datasets_bucket, workflow=workflow, retrainer_sa=retrainer)
