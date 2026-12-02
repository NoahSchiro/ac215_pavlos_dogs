# AC215 Project: Gaze Tracking Maze

Final project for AC215 @ Harvard, Fall 2026. Players steer Pavlos through a maze to the cheese using [gaze tracking](https://en.wikipedia.org/wiki/Eye_tracking) (or arrow keys), solo or racing a friend. The gaze model runs in the browser on webcam frames, so frames never leave the device. Full proposal [here](./proposal/README.md).

**Design:** the [MS4 application design](./ms4_deliverables/application-design.md) covers the user flows with screenshots, the solution and technical architecture, data flow and sequence diagrams, the API contracts and the code organization.

## Application components

| Path | Description |
| --- | --- |
| `./proposal/` | Project proposal (Typst). |
| `./model/` | Data preprocessing, gaze-estimation model training, and ONNX export. See [model README](./model/README.md). |
| `./ui/` | React + TypeScript + Vite frontend: camera-based calibration, in-browser gaze inference, and the maze game (solo and race). Multi-stage Docker build (Node builds, Nginx serves). See [UI README](./ui/README.md). |
| `./race_server/` | FastAPI backend for two-player races: rooms, move validation and shared state over WebSockets. See [race server README](./race_server/README.md). |
| `./deploy/` | GCP deployment scripts, monitoring, and the end-to-end smoke test. See [deploy README](./deploy/README.md). |
| `./ms4_deliverables/` | MS4 application design document and screenshots. |
| `docker-compose.yml` | Runs the app (UI + race server); training is opt-in. |

## Setup

Prerequisites: [git lfs](https://git-lfs.com), [uv](https://docs.astral.sh/uv/), Node 24, Docker.

**Data** (`./data/`, gitignored except for MPIIFaceGaze via git lfs):

- MPIIFaceGaze (no license restrictions): clone with `git lfs` installed, then
  ```bash
  tar -xzf data/MPIIFaceGaze.tar.gz -C data
  ```
- GazeCapture (license forbids redistribution): move the `tar` to `./data/`, then
  ```bash
  tar -xf ./data/GazeCapture.tar -C ./data/GazeCapture/
  cd data/GazeCapture/
  for file in *.tar.gz; do tar -xzf "$file" && rm "$file"; done
  ```

**Model**:

```bash
cd model && uv sync
```

Note: MediaPipe's runtime needs `libEGL`/`libGLESv2`/`libGL` on Linux.

**UI**:

```bash
cd ui && npm ci
```

## Usage

**Run the app** (from the project root; needs only Docker and a `git lfs` clone, which brings the trained model):

```bash
docker compose up --build
```

| Service | Local URL |
| --- | --- |
| UI (open this in Chrome, allow the camera) | **http://localhost:8080** |
| Race server API (interactive docs at `/docs`) | http://localhost:8000 |

The UI serves the already-trained ONNX model (`ui/public/models/gazenet.onnx`) and finds the race server on port 8000 with no extra configuration. To run just one service: `docker compose up ui` or `docker compose up race-server`.

**Training** is separate from running the app. Either in Docker (unpacks MPIIFaceGaze first):

```bash
docker compose up train
```

or from `./model/`, with data unpacked:

```bash
uv run train.py            # add --help to see options
```

## Testing

CI ([`.github/workflows/ci.yml`](./.github/workflows/ci.yml)) runs on every pull request and every push to `master`: it lints, builds every Docker image, runs the suites below, and fails if coverage drops under 70%. Each run's summary page shows the coverage tables.

| Suite | Tools | What it covers | In CI |
| --- | --- | --- | --- |
| Model | pytest, pytest-cov, mypy, ruff | Unit: dataset adapters, augmentation, calibration, metrics, model shapes | Yes, coverage ≥ 70% |
| Race server | pytest, pytest-cov, FastAPI TestClient, ruff | Unit: maze generation, room rules. Integration: a full two-player race over real HTTP and WebSocket calls, rejected moves, full rooms, origin checks | Yes, coverage ≥ 70% |
| UI (`app` project) | Vitest, Testing Library, jsdom, oxlint | Unit: calibration math, steering, recentering, smoothing. Integration: whole-screen user flows (home, calibration, solo maze, race against a fake server) | Yes, coverage ≥ 70% |
| UI (`vision` project) | Vitest browser mode (Chrome) | Browser preprocessing and ONNX inference match the Python reference outputs | No: needs a desktop Chrome |
| End-to-end smoke | Playwright (headless Chrome), Docker | System: the production UI image with a fake webcam showing a face, from the home screen until the maze is tracking gaze | Yes, loading the published model |

## Running tests manually

To replicate CI test results locally:

**Model** (from `./model/`):

```bash
uv run pytest --cov=. --cov-fail-under=70
uv run mypy .
uv run ruff check .
```

**Race server** (from `./race_server/`):

```bash
uv run pytest --cov=app --cov-fail-under=70
uv run ruff check .
uv run ruff format --check .
```

**UI** (from `./ui/`):

```bash
npm run lint
npm run build
npm test                        # vitest, all projects (vision tests need a desktop browser)
npm test -- --project app --coverage   # jsdom-only project, as CI runs it
```

**End-to-end smoke test** (UI face tracking in a real browser; needs only Docker):

```bash
deploy/smoke-test.sh                     # build ui/ and test that image (needs the git-lfs model)
MODEL_URL=https://storage.googleapis.com/<bucket>/models/<version>/gazenet.onnx \
  deploy/smoke-test.sh                   # same, loading a published model, as CI does
deploy/smoke-test.sh https://<service>   # test a live deployment
```
