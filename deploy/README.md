# Deploying the app

Inference happens in the user's browser, so the server only serves static
files. That decides most of what follows:

- **A plain Deployment behind a Service and a Gateway.** The app is a container
  serving files (nginx), which is exactly what a Deployment does. Traffic
  enters through a `Gateway` + `HTTPRoute` rather than an Ingress.
- **The model is a runtime configuration.** One UI image serves any model: the
  browser reads `MODEL_URL` from `/config.json`, which nginx renders from the
  container's environment at startup. The environment comes from a ConfigMap.
  A ConfigMap change alone does not restart pods, so deploy/deploy-ui.sh also
  hashes the config values into the deployment's `config-hash` annotation.
- **No pod touches Google APIs.** The browser fetches the model straight from
  the public bucket, so nothing in the cluster needs GCP IAM: no workload
  identity, no service accounts wired up.
- **Monitoring is optional and comes from the browser.** Cloud logs show page
  loads, never whether gaze tracking works. The UI beacons per-session
  aggregates to nginx's `/t`, one JSON line on stdout each; GKE ships
  container stdout to Cloud Logging by default. Setting `TELEMETRY=false` on
  a deploy mutes the beacons entirely.

Region is `us-east1` throughout. Keep Artifact Registry, the buckets, the
retraining jobs and the cluster together.

## One-time setup

The project's infrastructure is code: [`infra/`](../infra/README.md) (Pulumi)
creates the Artifact Registry repo, the **public-read** models bucket with
CORS so browsers may fetch from it, the private results and datasets buckets,
the retraining pipeline, the service accounts and the **GKE Autopilot
cluster** `gaze` (several minutes on the first `pulumi up`). Follow its
README, then:

```bash
export PROJECT=<your-project-id>
export MODELS_BUCKET=$PROJECT-gaze-models REGION=us-east1
```

`deploy/setup-gcp.sh` did part of this by hand before Pulumi. It is kept for
reference only; don't run it against a Pulumi-managed project.

Only models go in that bucket. **Never make the data bucket public:**
GazeCapture's license forbids redistributing the dataset.

## Publish a model

Each version lives at `models/<version>/gazenet.onnx` with its `metrics.json`,
and is never overwritten.

- **From the retraining pipeline:** a model that passes validation is
  published automatically and `models/latest.json` points to it. Publishing is
  not deploying: choose the production model with `deploy/promote-model.sh`,
  then deploy its `MODEL_URL` (see [`infra/README.md`](../infra/README.md)).
- **From `model/deploy.sh` (Cloud Run job):** the script ends by overwriting
  `models/latest/gazenet.onnx` in the models bucket.
- **From a local training run:**
  ```bash
  deploy/publish-model.sh model/checkpoints/20261107-120000
  # prints MODEL_URL=https://storage.googleapis.com/<bucket>/models/20261107-120000/gazenet.onnx
  ```

## Deploy

```bash
MODEL_URL=https://storage.googleapis.com/... deploy/deploy-ui.sh
```

This builds the image with Cloud Build and pushes it to Artifact Registry
(Cloud Build is still the linux/amd64 guard: a local build on an Apple
Silicon Mac would produce arm64), renders `deploy/deploy.yaml` with envsubst,
and applies it. The first deploy takes ~10 minutes (nodes get provisioned,
then the Gateway gets an IP); later deploys are a rolling pod swap.

Optional per-deploy knobs: `RACE_SERVER_URL` (see [Race server](#race-server-optional))
and `TELEMETRY=false` (no monitoring).

Then check the live deployment the way a user would:

```bash
deploy/smoke-test.sh http://<gateway-ip>
```

**Rolling back.** Image tags are git short SHAs and Artifact Registry keeps
them all, so every past build is still available without rebuilding.

- *Bad build:* `kubectl -n gaze rollout undo deployment/gaze-ui` brings back
  the previous image. Further back: `kubectl -n gaze rollout history
  deployment/gaze-ui`, then `undo --to-revision=<n>`.
- *Bad model or config:* rerun `deploy-ui.sh` with the previous `MODEL_URL`.
  Versions are immutable, so the old URL still resolves. (Rollout undo alone
  is not enough here: it reverts the pod template but not the ConfigMap,
  which is why config rollbacks go through the script — its config-hash
  annotation makes the apply roll pods.)
- *Deploying an old build from source:* `git checkout <sha>` first — the
  script tags with the current short SHA, so the tag then matches the code.

## Scaling

Scaling is very simple:

```bash
kubectl -n gaze scale deployment/gaze-ui --replicas=2
```
![](./assets/kube_proof.png)

## Smoke test

`deploy/smoke-test.sh` drives the production UI in headless Chrome, with the
repo's MPII test face as the webcam. It passes once the maze reaches
"Tracking gaze", keeps it, and the model loaded. It needs the maze's gaze
loop (PR #68) to be present. With no argument it builds
`ui/` and tests that image; with a URL it tests a deployment. It needs only
Docker.

It exists because nothing else exercises what users run. The vision tests use
the Vite dev server, and CI skips them entirely. A production-only bug (OpenCV
failing to load in the built bundle, every frame `pose_failed`) shipped
through all of them. Against that build this test fails; against the fix it
passes.

## Production monitoring (optional)

`TELEMETRY=false deploy-ui.sh` runs without monitoring. Otherwise every gaze
session beacons aggregates like this:

**What leaves the browser.** Counts, rates and timings per session, under a
random per-page id. No frames, no landmarks, no gaze coordinates.
`ui/src/telemetry.test.ts` asserts that.

| Beacon `ev` | Sent | Fields |
| --- | --- | --- |
| `start` | the model is requested (a gaze session starts) | `model`, `app` |
| `frames` | every 30 s, and when the page is hidden or closed | frame counts by outcome (`ok`, `face_not_detected`, `pose_failed`, …), `track_rate`, `lat_mean`/`lat_max` ms |
| `load_error` | model or face landmarker failed to load | `model` |

The numbers come from the vision pipeline's own events (`ui/src/vision/events.ts`):
`loadGazeModel`, `getLandmarker` and `predictGaze` report them, so every
caller is measured the same way and no screen needs instrumenting.

nginx validates every numeric field before logging. A malformed beacon can't
break or forge a log line: it is logged with zeros.

The JSON lines reach Cloud Logging with no setup — GKE ships container stdout
by default. **The log-based metric definitions in `deploy/monitoring/` are
still written for Cloud Run's log shape** (`resource.type="cloud_run_revision"`,
fields parsed directly out of `jsonPayload`), and GKE wraps each stdout line
as a string in `jsonPayload.log` under `resource.type="k8s_container"`. Until
their filters are rewritten, `setup-monitoring.sh` has nothing to aggregate;
treat it as the follow-up if you want charts and the load-error alert.

| Metric (after that rewrite) | Answers |
| --- | --- |
| `gaze_track_rate` | Is tracking working for people? It falls when faces stop being found or a model regresses. |
| `gaze_inference_latency` | How responsive is control? It's per-frame browser time, preprocessing plus ONNX. |
| `gaze_model_load_errors` | Can browsers load the model at all? **Alerted on.** |
| `gaze_sessions` | Usage, and the denominator for the error rate. |

## Race server (optional)

The UI supports a multiplayer race mode, but nothing here deploys a race
server. `RACE_SERVER_URL=<url> deploy-ui.sh` points the UI at one you deployed
yourself; unset, race mode falls back to the UI's default
(`http://localhost:8000`), and the script prints a note to that effect.

If you want it on the cluster, it is a small addition — one Deployment and
Service behind the same Gateway (its own hostname on an HTTPRoute) — with
three constraints that come from its
code: exactly one replica (rooms live in one process's memory), `strategy:
Recreate` (a rolling update just moves the outage), and a longer load-balancer
idle timeout (a `BackendConfig`; the default ~30 s kills a quiet websocket
mid-game). Race endpoints live under `/rooms`, so it needs its own host rule
or a `--root-path` prefix. Over plain HTTP the browser may open `ws://` to it;
once TLS exists on the UI, the race path needs `wss://` through the same load
balancer, or browsers on the HTTPS page will block it as mixed content.

## Teardown

```bash
PROJECT=$PROJECT deploy/cleanup.sh
```

Deletes the gaze namespace (pods, service, gateway and load balancer) and then
the cluster.

The cluster is managed by Pulumi, so also remove `cluster.build(...)` from
[`infra/__main__.py`](../infra/__main__.py) and run `pulumi up` (it then sees
the cluster is gone); otherwise the next `pulumi up` recreates it. Set
`GKE_DEPLOY_ENABLED` to `false` first. Run `cleanup.sh` before `pulumi up`,
not instead of it: deleting the namespace first is what releases the
Gateway's load balancer, which would otherwise be orphaned and keep billing.

The models, bucket, and Artifact Registry all are kept on purpose

## Running locally

Unchanged: `docker compose up` serves the UI on http://localhost:8080 with
the model bundled in the image (`git lfs pull` first). The same image honours
`MODEL_URL`, `TELEMETRY` and `PORT` if you set them. Telemetry lines print to
`docker compose logs ui`.

## Frontend CD on GKE

Pull requests run CI only. On a push to `master` (including a merged PR),
[CI](../.github/workflows/ci.yml) publishes the frontend image tagged with
the full commit SHA after all six checks pass. With GKE enabled, the next
job deploys that exact image. It leaves Cloud Run and the race server alone.
Frontend CD never starts training or changes `MODEL_URL`. To promote a model,
update the published model URL through the cluster configuration separately.

### Enable a deployment window

1. Provision the cluster and initial UI resources first. CD expects cluster
   `gaze` in `GCP_PROJECT` and `GCP_REGION` (currently `us-east1`), namespace
   `gaze`, Deployment `gaze-ui`, container `ui` on port 8080, and an HTTP
   Gateway named `gaze-ui` with a public address.
2. Reuse the Actions repository variables `GCP_PROJECT`, `GCP_REGION`,
   `WIF_PROVIDER` and `DEPLOYER_SA` used for publishing. The federated
   deployer also needs cluster access, permission to read and patch the
   Deployment, watch the rollout, list pods, port-forward and read the
   Gateway. The cluster must be able to pull the published image.
3. Under **Settings → Secrets and variables → Actions → Variables**, set
   `GKE_DEPLOY_ENABLED` to `true` before merging. Changing the variable alone
   does not start a run. Set it to `false` before teardown and let any active
   deployment finish. When false or unset, CI and publishing still run.

### Verify and recover

Rollouts run one at a time. A run skips the update if its SHA is no longer
the tip of `master`. Open **Actions → CI → Deploy frontend to GKE** for logs
and the run summary for the previous and requested images. After rollout,
Playwright checks model loading and gaze tracking through a loopback
port-forward on the Linux runner. This gives the camera a secure origin.
A separate request checks the public Gateway's `/healthz` response.

A failed rollout or smoke test fails the job. Inspect the live image and
logs before a manual rollback, especially if a newer deployment has run.
With kubectl connected to the intended cluster, use the previous image
from the run summary and verify recovery.

```bash
kubectl -n gaze get deployment gaze-ui -o wide
kubectl -n gaze logs deployment/gaze-ui -c ui --tail=100
PREVIOUS_IMAGE='<previous full image reference from the run summary>'
kubectl -n gaze set image deployment/gaze-ui "ui=$PREVIOUS_IMAGE"
kubectl -n gaze rollout status deployment/gaze-ui --timeout=10m
```
