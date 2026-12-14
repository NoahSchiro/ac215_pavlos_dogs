"""The GKE Autopilot cluster the UI runs on (deploy/deploy.yaml).

Only the cluster lives here. What runs on it (namespace, deployment, Gateway)
is applied with kubectl by deploy/deploy-ui.sh, and GitHub Actions rolls out
new images on every merge to master (deploy/rollout-ui.sh). The deployer
service account already has roles/container.developer (github.py).

Autopilot bills the cluster fee plus what running pods request, so the cluster
is not protected. To delete it, run deploy/cleanup.sh first (it removes the
Gateway's load balancer, which would otherwise be orphaned and keep billing),
then remove it from __main__.py and run `pulumi up`.
"""

import pulumi
import pulumi_gcp as gcp


def build(region: str, name: str, depends_on: list[pulumi.Resource]) -> gcp.container.Cluster:
    return gcp.container.Cluster(
        "gke",
        name=name,
        # A region, not a zone: CI connects with location=GCP_REGION.
        location=region,
        enable_autopilot=True,
        network="default",
        # VPC-native networking, with ranges GKE picks.
        ip_allocation_policy=gcp.container.ClusterIpAllocationPolicyArgs(),
        release_channel=gcp.container.ClusterReleaseChannelArgs(channel="REGULAR"),
        # deploy.yaml exposes the UI through a Gateway
        # (gke-l7-global-external-managed).
        gateway_api_config=gcp.container.ClusterGatewayApiConfigArgs(channel="CHANNEL_STANDARD"),
        deletion_protection=False,
        opts=pulumi.ResourceOptions(depends_on=depends_on),
    )
