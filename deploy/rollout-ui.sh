#!/usr/bin/env bash
# Run from the checkout root after GitHub Actions has selected the GKE cluster.
set -euo pipefail
: "${IMAGE:?missing published image}" "${GITHUB_SHA:?}" "${GITHUB_STEP_SUMMARY:?}"

# CI builds can finish out of order even when rollouts are serialized.
latest=$(git ls-remote --exit-code origin refs/heads/master | cut -f1)
if [[ "$latest" != "$GITHUB_SHA" ]]; then
  echo "Skipped $GITHUB_SHA because master is now $latest." | tee -a "$GITHUB_STEP_SUMMARY"
  exit 0
fi

kube=(kubectl -n gaze)
deployment=deployment/gaze-ui
previous=$("${kube[@]}" get "$deployment" -o 'jsonpath={.spec.template.spec.containers[?(@.name=="ui")].image}')
: "${previous:?could not find the current ui image}"
{
  echo '### GKE frontend rollout'
  echo "- Previous image: \`$previous\`"
  echo "- Requested image: \`$IMAGE\`"
} | tee -a "$GITHUB_STEP_SUMMARY"

"${kube[@]}" set image "$deployment" "ui=$IMAGE"
"${kube[@]}" rollout status "$deployment" --timeout=10m
echo 'Rollout completed.' >> "$GITHUB_STEP_SUMMARY"

# The HTTP Gateway cannot provide a secure camera origin. Test a ready pod
# on loopback and verify the public route separately.
"${kube[@]}" port-forward --address 127.0.0.1 "$deployment" 8080:8080 &
forward_pid=$!
trap 'kill "$forward_pid" 2>/dev/null || true' EXIT
curl -fsS --retry 15 --retry-delay 1 --retry-connrefused --max-time 3 http://127.0.0.1:8080/healthz
kill -0 "$forward_pid"
deploy/smoke-test.sh http://localhost:8080/
echo 'Browser smoke test passed.' >> "$GITHUB_STEP_SUMMARY"

ip=$("${kube[@]}" get gateways.gateway.networking.k8s.io gaze-ui -o 'jsonpath={.status.addresses[0].value}')
: "${ip:?gaze-ui Gateway has no public address}"
curl -fsS --retry 12 --retry-delay 5 --retry-connrefused --max-time 5 "http://$ip/healthz" | grep -x ok
echo "Public health check passed at http://$ip/healthz" >> "$GITHUB_STEP_SUMMARY"
