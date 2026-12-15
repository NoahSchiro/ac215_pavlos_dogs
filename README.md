# Gaze Maze: webcam gaze estimation in the browser

Final project for AC215 at Harvard, Fall 2026. Gaze Maze estimates where you are looking on the screen from an ordinary laptop webcam, and lets you steer a character through a maze with your eyes. The gaze model runs entirely in the browser, so webcam images never leave the device.

**Live app:** https://gaze-maze-565330594360.us-east1.run.app

Team: Noah Schiro, Minh-Thy Tyler, Gabriel Gonzalez, Rui Huang, Rongzhi Chen. The original proposal is in [`proposal/`](./proposal/README.md).

Contents: [How it works](#how-it-works) · [Repository structure](#repository-structure) · [Prerequisites](#prerequisites) · [Setup](#setup) · [Usage](#usage) · [Testing](#testing) · [Deployment](#deployment) · [Known issues and limitations](#known-issues-and-limitations)

## How it works

Each webcam frame goes through this pipeline in the browser:

1. **MediaPipe** finds face landmarks.
2. The face and both eyes are **cropped** and normalized.
3. **GazeNet**, a ResNet-18 based CNN exported to ONNX and run with ONNX Runtime Web, predicts a point on the screen.
4. A nine-point **calibration** fits a per-user ridge regression correction.
5. A **Kalman filter** smooths frame-to-frame jitter.
6. The gaze point **steers** the character through the maze.

The cloud side trains and publishes the model, serves the static app from a Kubernetes cluster, runs the multiplayer race server, and collects anonymous monitoring data.

## Repository structure

| Path | Description |
| --- | --- |
| [`model/`](./model/README.md) | Data preprocessing, GazeNet training and evaluation, ONNX export. Python, managed with uv. |
| [`ui/`](./ui/README.md) | React + TypeScript + Vite frontend: calibration, in-browser inference, the maze game and race mode. Served by nginx in a container. |
| [`race_server/`](./race_server/README.md) | FastAPI + WebSocket server for two-player races. It owns the maze, validates every move and picks the winner. |
| [`deploy/`](./deploy/README.md) | GCP setup, model publishing, Kubernetes manifests and deploy script, monitoring, and the end-to-end smoke test. |
| `data/` | Datasets (MPIIFaceGaze is tracked with git lfs). |
| `proposal/` | Project proposal (Typst). |
| `docker-compose.yml` | Runs the UI, the race server and training locally. |
| `.github/workflows/ci.yml` | CI/CD: lint, type checks, tests with coverage, container builds, and publishing the UI image on `master`. |

## Prerequisites

- [git lfs](https://git-lfs.com) (the dataset and the bundled model are stored with it)
- [Docker](https://docs.docker.com/get-docker/) with Docker Compose
- [uv](https://docs.astral.sh/uv/) for the Python projects (`model/`, `race_server/`)
- Node 24 for the UI
- For deployment only: the [gcloud CLI](https://cloud.google.com/sdk/docs/install) with `gke-gcloud-auth-plugin`, `kubectl`, `envsubst`, and a Google Cloud project with billing enabled

On Linux, MediaPipe's runtime also needs `libEGL`, `libGLESv2` and `libGL`.

## Setup

```bash
git lfs install
git clone https://github.com/NoahSchiro/ac215_pavlos_dogs.git
cd ac215_pavlos_dogs
```

### Run the app (one command)

```bash
docker compose up ui race-server
```

- App: http://localhost:8080
- Race server: http://localhost:8000 (interactive API docs at http://localhost:8000/docs)

No other configuration is needed. `docker compose up` with no service names also starts a training run if the data is present.

### Development setup

```bash
# UI, with hot reload at http://localhost:5173
cd ui && npm ci && npm run dev

# Race server at http://localhost:8000
cd race_server && uv sync && uv run uvicorn app.main:app --reload --port 8000

# Model
cd model && uv sync
```

### Data (only needed for training)

- **MPIIFaceGaze** (no license restrictions) comes with the clone:
  ```bash
  tar -xzf data/MPIIFaceGaze.tar.gz -C data
  ```
- **GazeCapture** (license forbids redistribution): place the `tar` in `./data/`, then
  ```bash
  tar -xf ./data/GazeCapture.tar -C ./data/GazeCapture/
  cd data/GazeCapture/
  for file in *.tar.gz; do tar -xzf "$file" && rm "$file"; done
  ```

## Usage

### Playing

1. Open the app in Chrome or Safari and allow the camera.
2. **Calibrate:** look at each of the nine targets and press Space. Calibration is saved in the browser.
3. Optional: **Validate calibration** runs a four-point accuracy check and reports the raw and corrected mean error.
4. **Maze → Single player:** look where you want Pavlos to go. The crosshair shows the predicted gaze point. Arrow keys also work.
5. **Maze → Race a friend:** one player clicks **Create race** and shares the four-letter code; the other enters it to join. Both players get the same maze, and the opponent appears as a faded ghost.

### Race server API

```bash
curl -X POST http://localhost:8000/rooms      # returns {"code": "ABCD"}
curl http://localhost:8000/rooms/ABCD         # room status
curl http://localhost:8000/health
```

Players then connect to `ws://localhost:8000/rooms/ABCD/ws` and send `{"type": "move", "direction": "up"}`. The full message format is in the [race server README](./race_server/README.md).

### Training a model

```bash
cd model
uv run train.py         
```

Runs are tracked in Weights & Biases when you pass `--wandb <project>`. See the [model README](./model/README.md).

## Testing

CI runs all of the following on every pull request. To reproduce locally:

```bash
# Model
cd model && uv run pytest --cov=. --cov-fail-under=70 && uv run ty check && uv run ruff check .

# Race server (unit tests plus API integration tests over HTTP and WebSockets)
cd race_server && uv run pytest && uv run ty check && uv run ruff check . && uv run ruff format --check .

# UI
cd ui && npm run lint && npm run build && npm test -- --project app --coverage

# End-to-end smoke test (real browser, fake webcam; needs only Docker)
deploy/smoke-test.sh                     # build ui/ and test that image
deploy/smoke-test.sh http://<address>    # test a live deployment
```

### Coverage

CI enforces at least 70% line coverage on `model/` (`--cov-fail-under=70`) and on `ui/` (Vitest coverage thresholds).

| Code | Line coverage |
| --- | --- |
| `model/` | 92% as reported by CI (118 tests); 86% counting source files only |
| `race_server/` (the API) | 99% (26 tests) |
| `ui/` | 79% (314 tests) |

Not covered by automated tests:

- `race_server/`: three lines are uncovered. `Room.move` in `app/game.py` for a move from an unknown player id, and the handler in `app/main.py` for a send that fails because the socket just closed.
- `ui/src/vision/` (`cv.ts`, `model.ts`, `utils.ts`, under 5%): the image preprocessing and ONNX inference. These need a real browser, so they are covered by the browser-mode vision tests, which CI does not run, and by the smoke test.
- `ui/src/gaze/useGazeTracking.ts` (45%): the hook that ties the camera, the model and the frame loop together. The unit tests mock it.
- `model/train.py` (0%): the command-line entry point that parses arguments and starts a run. The training loop, data loading, metrics and export it calls are tested (`model/src/`, 96%).
- `model/src/training/logging.py` (81%): the Weights & Biases logging path.
- The live webcam, real MediaPipe inference in a browser, and two real browsers racing each other are exercised only by the smoke test and manual testing.
- The deployment scripts in `deploy/` are not unit tested.

## Deployment

The UI is deployed in two places: on Cloud Run, which serves the public app over HTTPS, and on a GKE Autopilot cluster, described below. Full details, including rollback and teardown, are in the [deploy README](./deploy/README.md). In short:

```bash
# 1. One-time setup: Artifact Registry repo, public models bucket, and the GKE cluster "gaze"
export PROJECT=<project-id>
deploy/setup-gcp.sh

# 2. Publish a trained model to the versioned models bucket; prints MODEL_URL
deploy/publish-model.sh model/checkpoints/<run>

# 3. Build the UI image, render deploy/deploy.yaml and apply it to the cluster
MODEL_URL=<from step 2> RACE_SERVER_URL=<race server url> deploy/deploy-ui.sh

# 4. Check the live deployment end to end
deploy/smoke-test.sh http://<gateway-ip>
```

`deploy/deploy.yaml` defines a Namespace, a ConfigMap, a Deployment (`gaze-ui`), a Service, and a Gateway with an HTTPRoute.

- **Switching or rolling back a model:** rerun `deploy-ui.sh` with a different `MODEL_URL`. The browser reads the model address from `/config.json`, so the image is not rebuilt for a model change.
- **Rolling back a build:** `kubectl -n gaze rollout undo deployment/gaze-ui`.
- **Race server:** deployed separately on Cloud Run (see the [race server README](./race_server/README.md)); the UI is pointed at it with `RACE_SERVER_URL`.
- **Teardown:** `PROJECT=$PROJECT deploy/cleanup.sh`.

### Scaling

```bash
kubectl -n gaze get deployment gaze-ui                    # starts at 1 replica
kubectl -n gaze scale deployment/gaze-ui --replicas=2     # scale up
kubectl -n gaze get pods                                  # the new pods
kubectl -n gaze scale deployment/gaze-ui --replicas=1     # scale back down
```

Scaling from one replica to two and back to one on the cluster:

![Terminal output: one gaze-ui pod running, scaling to two replicas with two pods running, then scaling back to one replica with one pod running](./deploy/assets/kube_proof.png)

### CI/CD

[`.github/workflows/ci.yml`](./.github/workflows/ci.yml) runs lint, type checks, tests and container builds for `model/`, `ui/` and `race_server/` on every pull request. After CI passes on `master`, the `publish-ui` job pushes the frontend image to Artifact Registry, and the `deploy-ui` job rolls it out to the GKE cluster with [`deploy/rollout-ui.sh`](./deploy/rollout-ui.sh). The rollout updates the deployment's image, waits for the new pods, runs the browser smoke test against a pod, and checks the public health endpoint. The deploy job runs when the repository variable `GKE_DEPLOY_ENABLED` is set to `true`.

### Model retraining and validation

Retraining is automated, with its cloud infrastructure declared with Pulumi in [`infra/`](./infra/README.md). A run starts when a new dataset version is uploaded (`deploy/upload-dataset.sh`) or when a change to the model code is merged ([`retrain.yml`](./.github/workflows/retrain.yml)). It preprocesses the data, trains, and validates the new model on a held-out participant. A model is published only if it passes these checks:

| Check | Threshold |
| --- | --- |
| Mean screen-fraction error after calibration | at most 0.10 |
| Compared with the production model on the same test set | at most 5% worse |
| Input and output names and shapes | must match what the browser feeds the model |

Published models are versioned and never overwritten. Promoting one to production, or rolling back, is `deploy/promote-model.sh <version>`.

## Known issues and limitations

**Accuracy**

- Gaze accuracy depends heavily on lighting, camera quality, posture and distance from the screen. Dim or uneven lighting and a low camera angle make tracking noticeably worse.
- Predictions are approximate, not pixel-precise. The game compensates with a large drive area around the character and with smoothing; the model is not accurate enough for fine pointing.
- The training data (MPIIFaceGaze) covers a small number of participants, so accuracy varies between people.
- The app was built and tuned for laptops. It loads on phones, but tracking there is untested and likely worse.

**Calibration**

- A calibration is tied to the camera, window size and full-screen state it was captured in. If any of these change, or you move, recalibrate.
- Calibration is stored in the browser, so it does not follow you to another browser or device.

**Browser and network**

- Supported browsers are current Chrome and Safari.
- Browsers only allow webcam access over HTTPS or on `localhost`. The Kubernetes Gateway serves plain HTTP on an IP address, so the camera, and with it gaze tracking, is not available at the cluster address; the game falls back to arrow keys there. The public app is served from Cloud Run over HTTPS. Adding a domain name and a TLS certificate to the Gateway would remove this limitation.
- The first visit downloads the 46 MB model, which is slow on a weak connection.

**Multiplayer**

- The race server keeps rooms in memory and runs as a single instance. A restart ends races in progress, and scaling beyond one instance would need shared storage such as Redis.
- The race server is not deployed on the cluster; it runs on Cloud Run.
- Races are limited to two players. Rooms nobody joins expire after 10 minutes, and the number of rooms is capped.

**Deployment and monitoring**

- `deploy/deploy-ui.sh` uploads the whole `ui/` working directory, including uncommitted files. A stray file that fails type checking will fail the cloud build, so deploy from a clean checkout.
- The log-based metric definitions in `deploy/monitoring/` were written for Cloud Run's log format. On GKE the telemetry lines still reach Cloud Logging, but the metrics and alert need their filters rewritten before they aggregate.

**Testing**

- The UI's vision tests (TypeScript preprocessing checked against Python reference outputs) need a desktop browser, so CI runs only the jsdom test project.

## Links

* **Video presentation**: https://www.youtube.com/watch?v=uYBXiTqTNws
* **Blog post**: https://medium.com/@noahschiro_81378/look-ma-no-hands-a-look-into-hands-free-computer-input-mediums-45ad3200970e
