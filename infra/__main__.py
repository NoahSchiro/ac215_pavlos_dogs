"""GCP infrastructure for the gaze maze. See README.md for how to run it."""

import pulumi

import foundation
import github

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
