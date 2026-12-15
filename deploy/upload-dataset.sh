#!/usr/bin/env bash
# Upload a new dataset version, which starts the retraining pipeline.
#
#   deploy/upload-dataset.sh mpiifacegaze data/MPIIFaceGaze.tar.gz [version]
#
# The archive must contain the dataset's top-level folder (MPIIFaceGaze/).
# The version defaults to today's date (YYYYMMDD); versions sort by name and
# the newest is "latest". Existing versions are never overwritten.
#
# The datasets bucket is private: GazeCapture's license forbids
# redistributing the data, so never make it public.
set -euo pipefail
DATASET="${1:?usage: upload-dataset.sh <dataset> <archive.tar.gz> [version]}"
ARCHIVE="${2:?usage: upload-dataset.sh <dataset> <archive.tar.gz> [version]}"
VERSION="${3:-$(date +%Y%m%d)}"
PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
DEST="gs://$PROJECT-gaze-datasets/$DATASET/$VERSION.tar.gz"

[[ "$ARCHIVE" == *.tar.gz && -f "$ARCHIVE" ]] || { echo "$ARCHIVE is not a .tar.gz file" >&2; exit 1; }
[[ "$VERSION" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "version may only use letters, digits, . _ -" >&2; exit 1; }
if gcloud storage ls "$DEST" >/dev/null 2>&1; then
  echo "$DEST already exists; pick a new version" >&2
  exit 1
fi

# The upload finishing is the trigger, so it happens exactly once per version.
# A parallel (composite) upload would also write temporary pieces to the
# bucket, each firing its own event; the workflow ignores them, but one
# upload should mean one event.
CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED=False gcloud storage cp "$ARCHIVE" "$DEST"
cat <<EOF
uploaded $DEST
retraining started; follow it with:
  gcloud workflows executions list retrain --location us-east1 --limit 3
EOF
