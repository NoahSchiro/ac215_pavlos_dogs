#!/usr/bin/env bash
# Build the UI image and deploy it to the gaze GKE cluster with kubectl.
#
#   PROJECT=my-project MODEL_URL=https://storage.googleapis.com/... deploy/deploy-ui.sh
#
# MODEL_URL is what deploy/publish-model.sh printed.
#
# Prerequisite: deploy/setup-gcp.sh has created the cluster; this script runs
# `gcloud container clusters get-credentials` itself, so kubectl just works.
set -euo pipefail
: "${PROJECT:?set PROJECT}"
: "${MODEL_URL:?set MODEL_URL to a published model (deploy/publish-model.sh prints it)}"
REGION="${REGION:-us-east1}"
RACE_SERVER_URL="${RACE_SERVER_URL:-}"
if [[ -z "$RACE_SERVER_URL" ]]; then
  echo "note: RACE_SERVER_URL is not set; race mode will say no race server is" >&2
  echo "  configured. Set it to a deployed race-server URL to enable race mode." >&2
fi
REPO="${REPO:-gaze}"
CLUSTER="${CLUSTER:-gaze}"
NS="gaze"
ROOT="$(git rev-parse --show-toplevel)"
VERSION="${VERSION:-$(git -C "$ROOT" rev-parse --short HEAD)}"
IMAGE="$REGION-docker.pkg.dev/$PROJECT/$REPO/gaze-ui:$VERSION"
TELEMETRY="${TELEMETRY:-true}"
APP_VERSION="${APP_VERSION:-$VERSION}"

command -v envsubst >/dev/null || {
  echo "envsubst not found" >&2
  exit 1
}
command -v kubectl >/dev/null || {
  echo "kubectl not found" >&2
  exit 1
}
command -v gke-gcloud-auth-plugin >/dev/null || {
  echo "gke-gcloud-auth-plugin not found; install it:" >&2
  echo "  gcloud components install gke-gcloud-auth-plugin" >&2
  exit 1
}

# Build container
gcloud builds submit "$ROOT/ui" --project "$PROJECT" --tag "$IMAGE"
gcloud container clusters get-credentials "$CLUSTER" --region "$REGION" --project "$PROJECT"

CONFIG_HASH="$(printf '%s' "$MODEL_URL|$TELEMETRY|$APP_VERSION|$RACE_SERVER_URL" | git hash-object --stdin | cut -c1-16)"
export IMAGE MODEL_URL TELEMETRY APP_VERSION RACE_SERVER_URL CONFIG_HASH
envsubst '$IMAGE $MODEL_URL $TELEMETRY $APP_VERSION $RACE_SERVER_URL $CONFIG_HASH' \
  < "$ROOT/deploy/deploy.yaml" | kubectl apply -f -

kubectl -n "$NS" rollout status deployment/gaze-ui --timeout=10m

echo "waiting for the gateway IP (may take several minutes on first deploy)"
IP=""
for _ in $(seq 1 60); do
  IP="$(kubectl -n "$NS" get gateway gaze-ui -o jsonpath='{.status.addresses[0].value}' 2>/dev/null || true)"
  [[ -n "$IP" ]] && break
  sleep 10
done

if [[ -n "$IP" ]]; then
  echo "deployed $VERSION at http://$IP"
else
  echo "deployed $VERSION; gateway IP still provisioning, check: kubectl -n $NS get gateway gaze-ui"
fi
