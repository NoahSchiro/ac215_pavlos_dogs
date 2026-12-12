# Deploying the app: Cloud Run, a published model, production monitoring

```
 Vertex AI pipeline  ──publish──▶  gs://MODELS_BUCKET/models/<version>/gazenet.onnx   (public, CORS)
 (or publish-model.sh)                         ▲
                                               │ browser fetches the model directly
 Cloud Run service "gaze-maze" ──serves UI──▶ browser ── runs the model on the webcam, locally
   nginx, MODEL_URL=<that URL>                 │
        ▲                                      │ aggregate telemetry beacons (/t)
        └──────── stdout JSON ◀────────────────┘
                     │
            Cloud Logging ──▶ log-based metrics ──▶ Cloud Monitoring (charts, alert)
```

Inference happens in the user's browser, so the server only serves static
files. That decides most of what follows:

- **Cloud Run *service*, not a Cloud Run *function*.** The app is a container
  serving files (nginx), which is exactly what a service runs. Functions
  deploy request-handling code from source. There is no request handler here,
  and one would put an inference round trip where none is needed.
- **The model is runtime configuration.** One UI image serves any model: the
  browser reads `MODEL_URL` from `/config.json`, which nginx renders from the
  container's environment at startup. Promoting a newly trained model is a
  redeploy with a different `MODEL_URL`, not a rebuild, and rolling back is
  switching to the previous revision.
- **Monitoring has to come from the browser.** Cloud Run's request logs show
  page loads, never whether gaze tracking works. The UI beacons per-session
  aggregates, which become metrics (below).

Region is `us-east1` throughout, matching `pipeline/submit.py`. Keep Artifact
Registry, Vertex AI, the buckets and Cloud Run together.

## One-time setup

Run these from [Cloud Shell](https://shell.cloud.google.com) (it has `gcloud`
and Docker) or anywhere with the gcloud CLI.

```bash
export PROJECT=<your-project-id>
deploy/setup-gcp.sh
export MODELS_BUCKET=$PROJECT-gaze-models REGION=us-east1
```

This creates the Artifact Registry repo, and a **public-read** bucket for
published models with CORS so browsers may fetch from it. It also gives
Vertex AI's service account write access to that bucket.

Only models go in that bucket. **Never make the data bucket public:**
GazeCapture's license forbids redistributing the dataset.

## Publish a model

Each version lives at `models/<version>/gazenet.onnx` with its `metrics.json`,
and is never overwritten. That's what makes caching it forever and rolling
back to it safe.

- **From the Vertex pipeline:** the pipeline's last step publishes the run it
  trained and logs the resulting `MODEL_URL` (see `pipeline/README.md`).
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

This builds the image with Cloud Build and deploys it as a new revision.
Cloud Build is used rather than a local `docker build` because Cloud Run
requires linux/amd64, and an Apple Silicon Mac builds arm64 by default.

Then check the live deployment the way a user would:

```bash
deploy/smoke-test.sh https://gaze-maze-<hash>-ue.a.run.app
```

To roll back, list the revisions with `gcloud run revisions list --service
gaze-maze` and pin traffic to an earlier one:

```bash
gcloud run services update-traffic gaze-maze --to-revisions <revision>=100
```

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

## Production monitoring

```bash
deploy/setup-monitoring.sh                      # metrics, plus an alert with no recipient
ALERT_CHANNEL=projects/$PROJECT/notificationChannels/<id> deploy/setup-monitoring.sh
```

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

**Metrics** (`logging.googleapis.com/user/…`), all split by model version:

| Metric | Answers |
| --- | --- |
| `gaze_track_rate` | Is tracking working for people? It falls when faces stop being found or a model regresses. |
| `gaze_inference_latency` | How responsive is control? It's per-frame browser time, preprocessing plus ONNX. |
| `gaze_model_load_errors` | Can browsers load the model at all? **Alerted on.** |
| `gaze_sessions` | Usage, and the denominator for the error rate. |

In Metrics Explorer, chart `gaze_track_rate` with the 50th percentile, grouped
by `model`, to compare a new model against the old one in production.
Cloud Run's own metrics (request count, latency, instance count) need no setup.

## Running locally

Unchanged: `docker compose up` serves the UI on http://localhost:8080 with
the model bundled in the image (`git lfs pull` first). The same image honours
`MODEL_URL`, `TELEMETRY` and `PORT` if you set them. Telemetry lines print to
`docker compose logs ui`.

## Frontend CD on GKE

Pull requests run CI only. On a push to `master` (including a merged PR),
[CI](../.github/workflows/ci.yml) publishes the frontend image tagged with
the full commit SHA after all five checks pass. With GKE enabled, the next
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
