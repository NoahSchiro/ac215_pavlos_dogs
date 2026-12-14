# AC215 Project: Gaze Tracking Maze

Final project for AC215 @ Harvard, Fall 2026. Users guide a ball through a maze using [gaze tracking](https://en.wikipedia.org/wiki/Eye_tracking). Full proposal [here](./proposal/README.md).

## Application components

| Path | Description |
| --- | --- |
| `./proposal/` | Project proposal (Typst). |
| `./model/` | Data preprocessing, gaze-estimation model training, and export. See [model README](./model/README.md). |
| `./ui/` | React + TypeScript + Vite frontend: camera-based calibration, in-browser gaze inference, and the maze game. Multi-stage Docker build (Node builds, Nginx serves). |
| `./deploy/` | GCP deployment scripts and end-to-end smoke test. |
| `docker-compose.yml` | Runs training and the UI container. |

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

**Training** (from `./model/`, with data unpacked):

```bash
uv run train.py            # add --help to see options
```

**Everything with Docker Compose** (from the project root):

```bash
docker compose up          # builds and starts UI (and train, if data is present)
```

Open **http://localhost:8080**. To run just one service: `docker compose up ui` or `docker compose up train`.

## Running tests manually

To replicate CI test results locally:

**Model** (from `./model/`):

```bash
uv run pytest --cov=. --cov-fail-under=70
uv run mypy .
uv run ruff check .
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
deploy/smoke-test.sh                     # build ui/ and test that image
deploy/smoke-test.sh https://<service>   # test a live deployment
```

## Deployment

Please see the [deploy README](./deploy/README.md) for instructions on how to deploy.
