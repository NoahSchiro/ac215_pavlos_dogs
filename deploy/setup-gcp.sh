#!/usr/bin/env bash
# SUPERSEDED by infra/ (Pulumi), which now creates all of this, including
# the GKE cluster, and grants write access to the models bucket only to the
# gaze-publish service account. Kept for reference; don't run it against a
# Pulumi-managed project (it would re-grant the Compute Engine default account
# write access).
#
# One-time setup of the GCP project for serving. Safe to re-run.
#
#   PROJECT=my-project deploy/setup-gcp.sh
#
# Creates:
#   - the Artifact Registry repo both images live in (gaze-model, gaze-ui)
#   - a PUBLIC-READ bucket for published models, with CORS so browsers can
#     fetch them. Only models go here. Never make the data bucket public:
#     GazeCapture's license forbids redistributing it.
#   - write access to that bucket for the service account Vertex AI runs as,
#     so the pipeline's publish step can write to it
#   - a GKE Autopilot cluster the UI runs on (deploy/deploy.yaml). Pods are
#     billed for what they request while they run.
set -euo pipefail
: "${PROJECT:?set PROJECT to your GCP project id}"
REGION="${REGION:-us-east1}"
REPO="${REPO:-gaze}"
MODELS_BUCKET="${MODELS_BUCKET:-$PROJECT-gaze-models}"
HERE="$(cd "$(dirname "$0")" && pwd)"

echo "enabling APIs"
gcloud services enable --project "$PROJECT" \
  run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com \
  container.googleapis.com \
  aiplatform.googleapis.com logging.googleapis.com monitoring.googleapis.com

if ! gcloud artifacts repositories describe "$REPO" --project "$PROJECT" --location "$REGION" >/dev/null 2>&1; then
  echo "creating Artifact Registry repo $REPO in $REGION"
  gcloud artifacts repositories create "$REPO" --project "$PROJECT" \
    --location "$REGION" --repository-format docker
fi

if ! gcloud storage buckets describe "gs://$MODELS_BUCKET" --project "$PROJECT" >/dev/null 2>&1; then
  echo "creating models bucket gs://$MODELS_BUCKET in $REGION"
  gcloud storage buckets create "gs://$MODELS_BUCKET" --project "$PROJECT" \
    --location "$REGION" --uniform-bucket-level-access
fi
echo "making gs://$MODELS_BUCKET publicly readable, with CORS for browsers"
gcloud storage buckets add-iam-policy-binding "gs://$MODELS_BUCKET" \
  --member allUsers --role roles/storage.objectViewer >/dev/null
gcloud storage buckets update "gs://$MODELS_BUCKET" --cors-file "$HERE/gcs-cors.json"

SA="${PIPELINE_SA:-$(gcloud projects describe "$PROJECT" --format 'value(projectNumber)')-compute@developer.gserviceaccount.com}"
echo "letting $SA write models"
gcloud storage buckets add-iam-policy-binding "gs://$MODELS_BUCKET" \
  --member "serviceAccount:$SA" --role roles/storage.objectAdmin >/dev/null

CLUSTER="${CLUSTER:-gaze}"
if ! gcloud container clusters describe "$CLUSTER" --region "$REGION" --project "$PROJECT" >/dev/null 2>&1; then
  echo "creating Autopilot cluster $CLUSTER in $REGION (takes several minutes)"
  gcloud container clusters create-auto "$CLUSTER" --project "$PROJECT" --region "$REGION"
fi

echo "fetching cluster credentials for kubectl"
gcloud container clusters get-credentials "$CLUSTER" --region "$REGION" --project "$PROJECT"
if ! command -v gke-gcloud-auth-plugin >/dev/null 2>&1; then
  echo "note: kubectl talks to GKE through gke-gcloud-auth-plugin; install it:"
  echo "  gcloud components install gke-gcloud-auth-plugin"
fi

cat <<EOF

done. For the rest of the deploy:
  export PROJECT=$PROJECT REGION=$REGION MODELS_BUCKET=$MODELS_BUCKET CLUSTER=$CLUSTER
EOF
