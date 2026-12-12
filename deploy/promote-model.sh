#!/usr/bin/env bash
# Promote a published model version to production.
#
#   deploy/promote-model.sh                # show production, latest and recent versions
#   deploy/promote-model.sh <version>      # make <version> the production model
#   deploy/promote-model.sh <version> <run>  # same, for a model published before the
#                                          # pipeline (names its training run)
#
# The retraining pipeline publishes every model that passes validation and
# moves models/latest.json, but never changes production on its own: a person
# decides. This rewrites models/production.json, which the app's deploy reads
# for its MODEL_URL, and which the next retraining compares against and
# warm-starts from. Rolling back is promoting an earlier version.
set -euo pipefail
PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
MODELS="gs://$PROJECT-gaze-models/models"

show() { gcloud storage cat "$MODELS/$1" 2>/dev/null || echo "  (none)"; }

if [[ $# -eq 0 ]]; then
  echo "production:"; show production.json
  echo "latest:"; show latest.json
  echo "recent versions:"
  gcloud storage ls "$MODELS/" | grep '/$' | grep -v '/models/$' | sort -u | tail -5
  exit 0
fi

VERSION="$1"
validation="$(gcloud storage cat "$MODELS/$VERSION/validation.json" 2>/dev/null || true)"
gcloud storage ls "$MODELS/$VERSION/gazenet.onnx" >/dev/null 2>&1 ||
  { echo "no model at $MODELS/$VERSION/gazenet.onnx" >&2; exit 1; }
if [[ -n "$validation" ]] && ! grep -q '"passed": true' <<<"$validation"; then
  echo "$VERSION did not pass validation; refusing to promote it" >&2
  exit 1
fi
run_id="${2:-$(sed -n 's/.*"run_id": "\([^"]*\)".*/\1/p' <<<"$validation" | head -1)}"
run_json=null
[[ -n "$run_id" ]] && run_json="\"$run_id\""

tmp="$(mktemp)"
trap 'rm -f "$tmp"' EXIT
cat >"$tmp" <<EOF
{
  "version": "$VERSION",
  "model_url": "https://storage.googleapis.com/$PROJECT-gaze-models/models/$VERSION/gazenet.onnx",
  "run_id": $run_json,
  "promoted_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF
# Short cache: this file changes, unlike the versions it points at.
gcloud storage cp --cache-control "no-cache, max-age=0" "$tmp" "$MODELS/production.json"
echo "production is now $VERSION"
echo "deploy it: MODEL_URL=https://storage.googleapis.com/$PROJECT-gaze-models/models/$VERSION/gazenet.onnx"
