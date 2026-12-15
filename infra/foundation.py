"""What every other part builds on: APIs, the image registry, the buckets and
the service accounts the training pipeline runs as.

Two buckets, on purpose:
  - results (private): every training run's checkpoints and metrics,
    including runs that fail validation.
  - models (public, CORS): only models that passed validation. Browsers
    download the ONNX straight from here, so nothing unvalidated may land in it.
"""

from dataclasses import dataclass

import pulumi
import pulumi_gcp as gcp

APIS = [
    "artifactregistry.googleapis.com",
    "cloudbuild.googleapis.com",
    "container.googleapis.com",
    "eventarc.googleapis.com",
    "iam.googleapis.com",
    "iamcredentials.googleapis.com",
    "logging.googleapis.com",
    "monitoring.googleapis.com",
    "pubsub.googleapis.com",
    "run.googleapis.com",
    "storage.googleapis.com",
    "sts.googleapis.com",
    "workflowexecutions.googleapis.com",
    "workflows.googleapis.com",
]

# Same rule deploy/gcs-cors.json has always applied: any site may GET a model.
MODELS_CORS = [
    gcp.storage.BucketCorArgs(
        origins=["*"],
        methods=["GET", "HEAD"],
        response_headers=["Content-Type", "Content-Length", "ETag"],
        max_age_seconds=3600,
    )
]


@dataclass
class Foundation:
    apis: list[gcp.projects.Service]
    registry: gcp.artifactregistry.Repository
    registry_url: pulumi.Output[str]
    models_bucket: gcp.storage.Bucket
    results_bucket: gcp.storage.Bucket
    data_bucket: str
    train_sa: gcp.serviceaccount.Account
    publish_sa: gcp.serviceaccount.Account


def _adopt(import_existing: bool, resource_id: str) -> pulumi.ResourceOptions:
    """Options for a resource that already exists in the project.

    On the first `pulumi up` it is imported instead of created. It is
    protected, so `pulumi destroy` refuses to delete it, and retained, so
    removing it from this program only stops managing it.
    """
    return pulumi.ResourceOptions(
        import_=resource_id if import_existing else None,
        protect=True,
        retain_on_delete=True,
    )


def build(project: str, region: str, data_bucket: str, import_existing: bool) -> Foundation:
    apis = [
        gcp.projects.Service(
            api.split(".")[0],
            service=api,
            # Never switch an API off when this program changes: the app's
            # Cloud Run services depend on several of them.
            disable_on_destroy=False,
        )
        for api in APIS
    ]
    after_apis = pulumi.ResourceOptions(depends_on=apis)

    registry = gcp.artifactregistry.Repository(
        "registry",
        repository_id="gaze",
        location=region,
        format="DOCKER",
        opts=_adopt(
            import_existing, f"projects/{project}/locations/{region}/repositories/gaze"
        ).merge(after_apis),
    )
    registry_url = pulumi.Output.concat(
        region, "-docker.pkg.dev/", project, "/", registry.repository_id
    )

    models_name = f"{project}-gaze-models"
    models_bucket = gcp.storage.Bucket(
        "models",
        name=models_name,
        location=region.upper(),
        storage_class="STANDARD",
        uniform_bucket_level_access=True,
        public_access_prevention="inherited",
        cors=MODELS_CORS,
        soft_delete_policy=gcp.storage.BucketSoftDeletePolicyArgs(
            retention_duration_seconds=604800,
        ),
        opts=_adopt(import_existing, models_name).merge(after_apis),
    )
    # Public read is what lets browsers fetch the model; never remove it on
    # destroy, or the live app stops loading its model.
    gcp.storage.BucketIAMMember(
        "models-public-read",
        bucket=models_bucket.name,
        role="roles/storage.objectViewer",
        member="allUsers",
        opts=pulumi.ResourceOptions(retain_on_delete=True),
    )

    results_bucket = gcp.storage.Bucket(
        "results",
        name=f"{project}-gaze-results",
        location=region.upper(),
        storage_class="STANDARD",
        uniform_bucket_level_access=True,
        public_access_prevention="enforced",
        opts=pulumi.ResourceOptions(protect=True).merge(after_apis),
    )

    # Preprocess and train: read raw data and write the preprocessed cache
    # (both in the private data bucket), write runs to the results bucket.
    train_sa = gcp.serviceaccount.Account(
        "train-sa",
        account_id="gaze-train",
        display_name="Gaze training (preprocess + train jobs)",
        opts=after_apis,
    )
    # Validate and publish: read the test data and runs, write the models
    # bucket. The only identity that can put a model where browsers load it.
    publish_sa = gcp.serviceaccount.Account(
        "publish-sa",
        account_id="gaze-publish",
        display_name="Gaze model validation and publishing",
        opts=after_apis,
    )

    grants = [
        ("train-data", data_bucket, "roles/storage.objectAdmin", train_sa),
        ("train-results", results_bucket.name, "roles/storage.objectAdmin", train_sa),
        ("publish-data", data_bucket, "roles/storage.objectViewer", publish_sa),
        ("publish-results", results_bucket.name, "roles/storage.objectViewer", publish_sa),
        ("publish-models", models_bucket.name, "roles/storage.objectAdmin", publish_sa),
    ]
    for name, bucket, role, sa in grants:
        # IAMMember adds one grant and leaves every other grant on the bucket
        # alone; on the data bucket this is all Pulumi ever touches.
        gcp.storage.BucketIAMMember(
            name,
            bucket=bucket,
            role=role,
            member=sa.email.apply(lambda email: f"serviceAccount:{email}"),
        )

    return Foundation(
        apis=apis,
        registry=registry,
        registry_url=registry_url,
        models_bucket=models_bucket,
        results_bucket=results_bucket,
        data_bucket=data_bucket,
        train_sa=train_sa,
        publish_sa=publish_sa,
    )
