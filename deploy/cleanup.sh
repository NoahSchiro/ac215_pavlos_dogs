#!/usr/bin/env bash
# Tear down the resources the deploy runs that cost money.
#
#   PROJECT=my-project deploy/cleanup.sh
#
# Kept on purpose:
#   - gs://$PROJECT-gaze-models: the published models
#   - the gaze Artifact Registry repo: old image tags, pennies
set -euo pipefail
: "${PROJECT:?set PROJECT}"
REGION="${REGION:-us-east1}"
CLUSTER="${CLUSTER:-gaze}"
NS="gaze"

rules() {
  gcloud compute forwarding-rules list --project "$PROJECT" --filter "name~$NS" --format 'value(name)' 2>/dev/null
  gcloud compute forwarding-rules list --project "$PROJECT" --global --filter "name~$NS" --format 'value(name)' 2>/dev/null
}

if gcloud container clusters describe "$CLUSTER" --region "$REGION" --project "$PROJECT" >/dev/null 2>&1; then
  if command -v kubectl >/dev/null 2>&1; then
    echo "deleting namespace $NS (pods, service, ingress, load balancer)"
    gcloud container clusters get-credentials "$CLUSTER" --region "$REGION" --project "$PROJECT" >/dev/null
    kubectl delete namespace "$NS" --ignore-not-found --wait=false >/dev/null
  else
    echo "kubectl not found: cannot delete the namespace from here" >&2
  fi

  echo "waiting for the load balancer to tear down (a few minutes)"
  for _ in $(seq 1 60); do
    [[ -z "$(rules)" ]] && break
    sleep 10
  done
  if [[ -n "$(rules)" ]]; then
    echo "forwarding rules still exist after 10 minutes:" >&2
    rules >&2
    echo "deleting the cluster now would orphan them and keep billing." >&2
    echo "resolve (kubectl delete ns $NS, or install kubectl) and re-run this script." >&2
    exit 1
  fi

  echo "deleting Autopilot cluster $CLUSTER"
  gcloud container clusters delete "$CLUSTER" --region "$REGION" --project "$PROJECT" --quiet
else
  echo "cluster $CLUSTER not found; nothing to delete there"
  if [[ -n "$(rules)" ]]; then
    echo "orphaned forwarding rules from an earlier teardown:" >&2
    rules >&2
    echo "delete them by hand: gcloud compute forwarding-rules delete <name> --global --project $PROJECT --quiet" >&2
  fi
fi

echo "done. kept: the models bucket and the Artifact Registry repo (see header)."
