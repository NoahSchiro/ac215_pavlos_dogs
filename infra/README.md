# Infrastructure as code (Pulumi)

Everything model training, model publishing and CD need in GCP is declared in
this folder. `pulumi up` makes the project match it, so the setup is
reproducible instead of a list of one-off `gcloud` commands.

Running the app locally does not involve Pulumi: that is still
`docker compose up --build` from the repo root.

## What it manages

| File | Resources |
| --- | --- |
| [`foundation.py`](./foundation.py) | APIs; the `gaze` image registry; the models bucket (public, CORS) and results bucket (private); service accounts `gaze-train` and `gaze-publish` |
| [`github.py`](./github.py) | Keyless GitHub Actions login (Workload Identity Federation) and `gaze-deployer` for CD |
| [`pipeline.py`](./pipeline.py) | The retraining pipeline: datasets bucket, the three Cloud Run Jobs, the `retrain` workflow ([`workflows/retrain.yaml`](./workflows/retrain.yaml)), the Eventarc trigger, `gaze-pipeline` and `gaze-retrainer` |
| [`Pulumi.prod.yaml`](./Pulumi.prod.yaml) | Settings for this project: project id, region, data bucket, GitHub repo id, training image and machine size |

| Bucket | Access | Holds |
| --- | --- | --- |
| `<project>-gaze-datasets` | private | one archive per dataset version; an upload starts retraining |
| `ac215-gaze-data-rh` (data) | private, **not managed** | the preprocessed cache, under `cache/` |
| `<project>-gaze-results` | private | every training run, including rejected ones |
| `<project>-gaze-models` | **public read + CORS** | only models that passed validation; browsers download from here |

The data bucket is not managed by Pulumi: Pulumi only adds grants for the
pipeline's service accounts, so nothing here can change who else can read it.
The datasets and data buckets must stay private (GazeCapture's license
forbids redistribution). The app's Cloud Run services and the Kubernetes
workloads are deployed by CD, not by Pulumi.

The models bucket and the registry existed before Pulumi and were adopted
(imported), not recreated. They and the buckets are protected: `pulumi
destroy` refuses to delete them.

## Automated retraining

```
 deploy/upload-dataset.sh ──> datasets bucket ──Eventarc──┐
 merge to master touching model/** ──> .github/workflows/  ├──> workflow "retrain"
   retrain.yml (after a reviewer approves) ────────────────┘
        preprocess ──> train ──> validate and publish
```

Each step is a Cloud Run Job running [`model/pipeline.py`](../model/pipeline.py)
with the buckets mounted as folders:

1. **Preprocess** (8 vCPU, 32 GiB): unpacks the dataset version and runs the
   MediaPipe preprocessing into a cache keyed on the data version *and* a hash
   of the preprocessing code (`model/src/data`). Skipped when that cache
   already exists, so a training-only change does not redo it.
2. **Train** (8 vCPU, 32 GiB, CPU only: this project has no GPU quota):
   fine-tunes from the production model's checkpoint (`--weights`), or from
   ImageNet weights if there is none. `smoke` mode is 1 epoch on 2,000
   samples; `full` is 3 epochs on everything (about 4 hours on CPU).
3. **Validate and publish** (4 vCPU, 16 GiB): scores the new ONNX and the
   production ONNX on the same held-out participant (p14) with the browser's
   preprocessing and per-user calibration, then applies the gate:

   | Check | Threshold |
   | --- | --- |
   | Mean screen-fraction error after calibration | at most 0.10 |
   | Compared with production, on the same test set | at most 5% worse |
   | Input/output names and shapes, ImageNet normalization, screen_fraction output | must match what `ui/src/vision/model.ts` feeds |

   A model that passes is published to `models/<run id>/` (never
   overwritten) and `models/latest.json` moves to it. Every run, passed or
   not, gets `validation.json` in the results bucket saying why.

**Publishing is not deploying.** `models/production.json` names the model the
app should serve; only a person changes it:

```bash
deploy/promote-model.sh                 # production, latest, recent versions
deploy/promote-model.sh <version>       # promote (or roll back to) a version
```

### Triggers

- **New data:** `deploy/upload-dataset.sh mpiifacegaze path/to/MPIIFaceGaze.tar.gz`
  (version defaults to today's date). The workflow trains on that version.
- **Code change:** merging a PR that touches `model/src/**`, `train.py`,
  `pipeline.py`, the Dockerfile or the dependencies runs
  [`retrain.yml`](../.github/workflows/retrain.yml). It waits for a reviewer
  in the `training` environment, then builds the training image, points the
  jobs at it and starts the workflow on the latest dataset version. It can
  also be started from the Actions tab (smoke or full).
- **By hand:** `gcloud workflows run retrain --location us-east1 --data '{"mode": "smoke"}'`.

Only one run at a time: a run that starts while another is active returns
`skipped`. Each workflow execution returns the verdict (`status`,
`candidate_error`, `production_error`, `reasons`).

### GitHub setup (repo admin, once)

- Environment `training` (Settings → Environments) with required reviewers.
- Repo variables (Settings → Secrets and variables → Actions → Variables):
  `GCP_PROJECT`, `GCP_REGION`, `WIF_PROVIDER` and `RETRAINER_SA`, from
  `pulumi stack output wif_provider` and `retrainer_service_account`.

## Prerequisites

- [Pulumi CLI](https://www.pulumi.com/docs/install/) (`curl -fsSL https://get.pulumi.com | sh`)
- [uv](https://docs.astral.sh/uv/) and the [gcloud CLI](https://cloud.google.com/sdk/docs/install)
- An account with Editor and Project IAM Admin on the project:

```bash
gcloud auth login
gcloud auth application-default login     # the credentials Pulumi uses
gcloud config set project nodal-magnet-509121-i1
```

## Run it

State lives in a private bucket in the project, so anyone with access sees the
same state. The stack has no secrets, so its passphrase is empty.

```bash
cd infra
pulumi login gs://nodal-magnet-509121-i1-pulumi-state
export PULUMI_CONFIG_PASSPHRASE=""
pulumi stack select prod
pulumi install            # Python dependencies, via uv
pulumi preview --diff     # what would change; safe, changes nothing
pulumi up                 # apply (asks for confirmation)
pulumi stack output       # bucket names, registry URL, service accounts
```

Stack settings are in [`Pulumi.prod.yaml`](./Pulumi.prod.yaml). To stand the
same infrastructure up in another project, copy it to `Pulumi.<stack>.yaml`
with that project's id and data bucket, set `importExisting` to `"false"`
unless the buckets already exist, push a training image and set
`trainImage` to it, and run `pulumi stack init <stack>`. With GPU quota,
raise `trainCpu`/`trainMemory` or add a GPU to the train job.

## Checks

```bash
uv run ruff check . && uv run ruff format --check .
```
