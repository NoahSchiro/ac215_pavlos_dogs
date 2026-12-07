# Infrastructure as code (Pulumi)

Everything the training pipeline and model publishing need in GCP is declared
in this folder. `pulumi up` makes the project match it, so the setup is
reproducible instead of a list of one-off `gcloud` commands.

Running the app locally does not involve Pulumi: that is still
`docker compose up --build` from the repo root.

## What it manages

| Resource | Name | Notes |
| --- | --- | --- |
| APIs | Cloud Run, Artifact Registry, Eventarc, Workflows, IAM, ... | Never disabled by Pulumi |
| Image registry | `gaze` (Artifact Registry, us-east1) | Adopted from the old `setup-gcp.sh`; protected |
| Models bucket | `<project>-gaze-models` | **Public read + CORS**: browsers download the ONNX from here. Only validated models go in. Adopted; protected |
| Results bucket | `<project>-gaze-results` | Private: every training run, including rejected ones |
| Service account `gaze-train` | preprocess + train jobs | Read/write the data bucket and results bucket |
| Service account `gaze-publish` | validate + publish job | Read data and results; the only identity that writes the models bucket |

Not managed: the **data bucket** (`ac215-gaze-data-rh`). Pulumi only adds the
two grants above to it, so nothing here can ever change who else can read it.
It must stay private: GazeCapture's license forbids redistribution. The app's
Cloud Run services and the Kubernetes deployment are also outside this
program.

"Protected" means `pulumi destroy` refuses to delete it; "adopted" means it
existed before Pulumi and was imported, not recreated.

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
unless the buckets already exist, and run `pulumi stack init <stack>`.

## Checks

```bash
uv run ruff check . && uv run ruff format --check .
```
