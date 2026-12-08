"""Let GitHub Actions act in GCP without a stored key (Workload Identity
Federation).

A workflow asks GitHub for a short-lived OIDC token, Google checks it against
the provider below, and the workflow then acts as the deployer service
account. Only runs from this repository's deploy branch are accepted; the
repository is pinned by its numeric id, so a renamed or recreated repo with
the same name cannot get in.
"""

from dataclasses import dataclass

import pulumi
import pulumi_gcp as gcp

GITHUB_ISSUER = "https://token.actions.githubusercontent.com"


@dataclass
class GithubAccess:
    pool: gcp.iam.WorkloadIdentityPool
    provider_name: pulumi.Output[str]
    deployer_sa: gcp.serviceaccount.Account


def build(
    project: str,
    region: str,
    registry: gcp.artifactregistry.Repository,
    repo_id: str,
    branch: str,
    depends_on: list[pulumi.Resource],
) -> GithubAccess:
    after = pulumi.ResourceOptions(depends_on=depends_on)

    pool = gcp.iam.WorkloadIdentityPool(
        "github-pool",
        workload_identity_pool_id="github",
        display_name="GitHub Actions",
        opts=after,
    )
    provider = gcp.iam.WorkloadIdentityPoolProvider(
        "github-provider",
        workload_identity_pool_id=pool.workload_identity_pool_id,
        workload_identity_pool_provider_id="github",
        display_name="GitHub Actions OIDC",
        attribute_mapping={
            "google.subject": "assertion.sub",
            "attribute.repository": "assertion.repository",
            "attribute.repository_id": "assertion.repository_id",
            "attribute.ref": "assertion.ref",
        },
        attribute_condition=(
            f"assertion.repository_id == '{repo_id}' && assertion.ref == 'refs/heads/{branch}'"
        ),
        oidc=gcp.iam.WorkloadIdentityPoolProviderOidcArgs(issuer_uri=GITHUB_ISSUER),
    )

    deployer = gcp.serviceaccount.Account(
        "deployer-sa",
        account_id="gaze-deployer",
        display_name="GitHub Actions deployer (CD)",
        opts=after,
    )
    deployer_member = deployer.email.apply(lambda email: f"serviceAccount:{email}")

    # Push images, to the gaze repo only.
    gcp.artifactregistry.RepositoryIamMember(
        "deployer-registry-writer",
        project=project,
        location=region,
        repository=registry.repository_id,
        role="roles/artifactregistry.writer",
        member=deployer_member,
    )
    # Deploy to the Kubernetes cluster (kubectl apply / rollout).
    gcp.projects.IAMMember(
        "deployer-gke-developer",
        project=project,
        role="roles/container.developer",
        member=deployer_member,
    )
    # Workflows from this repo may act as the deployer. The provider's
    # condition has already limited which runs get this far.
    gcp.serviceaccount.IAMMember(
        "deployer-github-impersonation",
        service_account_id=deployer.name,
        role="roles/iam.workloadIdentityUser",
        member=pool.name.apply(
            lambda name: (
                f"principalSet://iam.googleapis.com/{name}/attribute.repository_id/{repo_id}"
            )
        ),
    )

    return GithubAccess(pool=pool, provider_name=provider.name, deployer_sa=deployer)
