"""GCP infrastructure for the gaze maze. See README.md for how to run it."""

import pulumi

import cluster
import foundation
import github
import pipeline

gcp_config = pulumi.Config("gcp")
config = pulumi.Config()

project = gcp_config.require("project")
region = gcp_config.require("region")

base = foundation.build(
    project=project,
    region=region,
    data_bucket=config.require("dataBucket"),
    import_existing=config.get_bool("importExisting") or False,
)

ci = github.build(
    project=project,
    region=region,
    registry=base.registry,
    repo_id=config.require("githubRepoId"),
    branch=config.get("deployBranch") or "master",
    depends_on=list(base.apis),
)

gke = cluster.build(
    region=region,
    name=config.get("clusterName") or "gaze",
    depends_on=list(base.apis),
)

retrain = pipeline.build(
    project=project,
    region=region,
    base=base,
    github_pool=ci.pool,
    repo_id=config.require("githubRepoId"),
    # Replaced by every training-code deploy; only used when a job is created.
    train_image=config.require("trainImage"),
    train_cpu=config.get("trainCpu") or "8",
    train_memory=config.get("trainMemory") or "32Gi",
)

pulumi.export("registry", base.registry_url)
pulumi.export("models_bucket", base.models_bucket.name)
pulumi.export(
    "model_base_url",
    base.models_bucket.name.apply(lambda b: f"https://storage.googleapis.com/{b}/models"),
)
pulumi.export("results_bucket", base.results_bucket.name)
pulumi.export("data_bucket", base.data_bucket)
pulumi.export("train_service_account", base.train_sa.email)
pulumi.export("publish_service_account", base.publish_sa.email)
# The two values GitHub Actions needs (repo variables WIF_PROVIDER, DEPLOYER_SA).
pulumi.export("wif_provider", ci.provider_name)
pulumi.export("deployer_service_account", ci.deployer_sa.email)
pulumi.export("datasets_bucket", retrain.datasets_bucket.name)
pulumi.export("retrain_workflow", retrain.workflow.name)
pulumi.export("retrainer_service_account", retrain.retrainer_sa.email)
pulumi.export("gke_cluster", gke.name)
