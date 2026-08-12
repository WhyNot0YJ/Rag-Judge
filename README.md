# RAGFlow × MultiHop-RAG × RAGChecker Benchmark

A reproducible, resumable benchmark for measuring **retrieval**, **generation**,
and **end-to-end RAG quality** without modifying any upstream project.

- [RAGFlow](https://github.com/infiniflow/ragflow) is the RAG system under test.
- [MultiHop-RAG](https://github.com/yixuantt/MultiHop-RAG) provides the corpus,
  questions, gold answers, gold evidence, and retrieval-evaluation methodology.
- [RAGChecker](https://github.com/amazon-science/RAGChecker) provides fine-grained
  retriever, generator, and overall RAG evaluation.
- This repository contains every adapter, runner, artifact converter, test, and
  report generator that connects them.

All inference uses Alibaba Cloud Model Studio (Bailian). The project does not
download or serve local LLM weights. Results are written only after real API
responses; unavailable measurements are `null`, never fabricated.

## Project status and truth in reporting

The executable pipeline and its tests live here. A checkout is not considered a
completed benchmark merely because unit tests pass: a published result must also
have passed corpus import, live retrieval, Bailian generation, RAGChecker, report
generation, the secret scan, and the final upstream-integrity check. Generated
reports state their actual sample count and experiment set.

The benchmark deliberately progresses through 5, 30, and 100-query gates.
Running all 2,556 questions is disabled until an operator has explicitly approved
the API budget. No example numbers in documentation are experimental results.

## Why this stack

**Why RAGFlow?** It provides the production-like ingestion, parsing, chunking,
embedding, hybrid retrieval, and optional reranking system being measured. The
integration uses its public HTTP API and its official Docker Compose deployment;
it never writes RAGFlow's MySQL or Elasticsearch indexes directly.

**Why MultiHop-RAG?** Its questions require evidence across multiple documents,
making it useful for diagnosing retrieval coverage and multi-document reasoning.
The adapter reads the pinned official data, creates deterministic internal IDs,
and preserves gold-evidence-to-document mappings.

**Why RAGChecker?** Answer overlap alone cannot distinguish missed evidence from
unsupported generation. RAGChecker v0.1.9 decomposes quality into claim-level
retriever, generator, and overall metrics. It runs unmodified in an isolated
evaluation environment through a JSON artifact boundary.

## Architecture

```mermaid
flowchart TD
  M[MultiHop-RAG] --> C[Corpus]
  M --> Q[Questions / GT / Gold evidence]
  C --> A[MultiHopAdapter]
  A -->|public ingestion API| R[RAGFlow]
  Q --> B[Benchmark runner]
  R -->|retrieve chunks| B
  Q --> O[Oracle gold evidence]
  O --> B
  B --> RR[Optional qwen3-rerank]
  RR --> G[Bailian qwen3-8b]
  G --> X[Durable result artifact]
  X --> ME[MultiHop retrieval evaluation]
  X --> RC[RAGChecker v0.1.9]
  RC --> J[Bailian qwen3.7-plus judge]
  ME --> RP[Metrics / bad cases / reports]
  J --> RP
```

The generator, prompt, temperature, context format, context budget, question set,
embedding model, and judge are fixed across retrieval experiments. Only the
retrieval strategy changes.

## Reproducibility lock and upstream integrity

[`upstreams.lock.yaml`](upstreams.lock.yaml) pins every upstream and both dataset
files by immutable revision and checksum:

| Component | Locked release/revision | Commit |
|---|---:|---|
| RAGFlow | `v0.26.4` | `cb93883f3f8c975eecb2fed81210effeb3bdb06f` |
| MultiHop-RAG | main snapshot | `cde8e844af14b3012f20158abc2854fe8458212a` |
| RAGChecker | `v0.1.9` | `9017b3263b82ea5354948c4db40a65bba94d779e` |
| MultiHop-RAG dataset | Hugging Face revision | `71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82` |

`make bootstrap` clones the three Git repositories beside this repository under
`../external/`, checks out detached commits, downloads the two data files, and
verifies size and SHA-256. It refuses to move a dirty upstream checkout. Neither
the upstream repositories nor downloaded data are included in this repository.

Run `make integrity` before and after every live benchmark. Passing means all
three repositories are at their locked SHA and both `git status --porcelain` and
`git diff` are empty. Docker runtime logs ignored by RAGFlow do not alter this
requirement.

## Prerequisites

- Git 2.40 or newer.
- Python 3.10–3.12 for the runner; Python 3.12 is recommended locally.
- Docker Engine/Desktop and Docker Compose 2.24.4 or newer with enough disk and memory for
  the official RAGFlow stack.
- An Alibaba Cloud Model Studio workspace in either China (Beijing,
  `cn-beijing`) or Singapore (`ap-southeast-1`). All four selected models must be
  callable in the same workspace.
- A Model Studio API key supplied at runtime through `DASHSCOPE_API_KEY`.
- A one-time RAGFlow model-provider setup and a RAGFlow public API key.
- GNU Make is convenient but optional. Bash and PowerShell wrappers are included.

No GPU is required by this project because model inference is remote.

## Quickstart

### Bash (Linux, macOS, WSL, or Git Bash)

```bash
git clone <integration-repository-url>
cd ragflow-multihop-benchmark
python -m venv .venv
source .venv/bin/activate
python -m pip install uv==0.8.22
python -m uv sync --extra dev --frozen
python -m rag_benchmark.setup_eval
bash scripts/bootstrap.sh
cp .env.example .env
```

Edit only non-secret values in the gitignored `.env`: set `BAILIAN_REGION` and
`BAILIAN_WORKSPACE_ID`, then keep the model defaults unless the final report will
explicitly record a reviewed change. Inject secrets into the current process:

```bash
read -rsp 'Bailian API key: ' DASHSCOPE_API_KEY; echo
export DASHSCOPE_API_KEY
bash scripts/start_ragflow.sh
```

Complete the one-time RAGFlow setup below, then inject its public API key without
printing it:

```bash
read -rsp 'RAGFlow API key: ' RAGFLOW_API_KEY; echo
export RAGFLOW_API_KEY
bash scripts/check_env.sh
bash scripts/import_dataset.sh
bash scripts/smoke_test.sh
```

### PowerShell (Windows)

```powershell
git clone <integration-repository-url>
Set-Location ragflow-multihop-benchmark
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install uv==0.8.22
python -m uv sync --extra dev --frozen
python -m rag_benchmark.setup_eval
.\scripts\bootstrap.ps1
Copy-Item .env.example .env
```

After setting the region and workspace in `.env`, inject the key without echoing
it and start RAGFlow:

```powershell
$secureKey = Read-Host "Bailian API key" -AsSecureString
[Environment]::SetEnvironmentVariable(
    "DASHSCOPE_API_KEY",
    [Net.NetworkCredential]::new("", $secureKey).Password,
    "Process"
)
.\scripts\start_ragflow.ps1
```

After the one-time RAGFlow setup:

```powershell
$secureRagflowKey = Read-Host "RAGFlow API key" -AsSecureString
[Environment]::SetEnvironmentVariable(
    "RAGFLOW_API_KEY",
    [Net.NetworkCredential]::new("", $secureRagflowKey).Password,
    "Process"
)
.\scripts\check_env.ps1
.\scripts\import_dataset.ps1
.\scripts\smoke_test.ps1
```

If local policy blocks a wrapper, use `Set-ExecutionPolicy -Scope Process Bypass`
or invoke its documented `python -m ...` command directly. The wrappers discover
`.venv` automatically and honor a `PYTHON` override. A Windows virtual
environment cannot be reused inside WSL (or vice versa); create a separate venv
in the environment that executes the wrappers.

## Alibaba Cloud Model Studio configuration

The locked default model roles are:

| Role | Model | Fixed behavior |
|---|---|---|
| Generator | `qwen3-8b` | temperature 0, thinking disabled |
| Judge / claim extractor / claim checker | `qwen3.7-plus` | temperature 0, thinking disabled |
| Embedding | `qwen3.7-text-embedding` | 1,024 dimensions |
| Reranker | `qwen3-rerank` | text reranking |

The runner derives workspace-dedicated endpoints from region and workspace ID:

| Region | OpenAI-compatible base URL | Rerank API base URL |
|---|---|---|
| Beijing | `https://{WorkspaceId}.cn-beijing.maas.aliyuncs.com/compatible-mode/v1` | `https://{WorkspaceId}.cn-beijing.maas.aliyuncs.com/compatible-api/v1` |
| Singapore | `https://{WorkspaceId}.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1` | `https://{WorkspaceId}.ap-southeast-1.maas.aliyuncs.com/compatible-api/v1` |

The reranker client appends `/reranks` to its base. If an enterprise gateway
requires explicit URLs, set both `BAILIAN_BASE_URL` and
`BAILIAN_RERANK_BASE_URL`; otherwise leave them empty. Never combine a workspace
from one region with another region's host.

Model names describe the intended experiment, but account availability is an
external precondition. Verify all four in the Model Studio console before a paid
run. If one is unavailable, stop and record the original model, reason,
replacement, capability difference, and price difference before changing
[`configs/models.yaml`](configs/models.yaml). `qwen3-8b` has an announced service
sunset on 2026-10-10; it remains pinned here to preserve the experiment and must
be revalidated before reproduction after that date.

Official references:

- [Model Studio OpenAI-compatible workspace endpoints](https://help.aliyun.com/en/model-studio/what-is-model-studio)
- [qwen3-rerank HTTP API](https://help.aliyun.com/zh/model-studio/text-rerank-api)
- [Embedding and rerank model guide](https://help.aliyun.com/en/model-studio/embedding-rerank-model/)
- [Current model pricing](https://help.aliyun.com/en/model-studio/model-pricing)

## One-time RAGFlow model-provider and API-key setup

This step intentionally uses supported RAGFlow configuration, not an internal
database or a patched backend.

1. Start the pinned official Compose stack with `make start` or the platform
   wrapper. Startup fails closed on the pinned upstream, Compose version, and
   rendered port-safety checks. The integration-only
   [`configs/ragflow.compose.override.yaml`](configs/ragflow.compose.override.yaml)
   uses the isolated project name `ragflow-multihop-benchmark`, leaves all data
   services (including Elasticsearch, MinIO, MySQL, and Redis) on the private
   Compose network, and publishes only the UI at `http://127.0.0.1` and public API
   at `http://127.0.0.1:9380`. It does not alter upstream files.
2. Open the RAGFlow UI, create or sign in to the local account, and open **Model
   providers**. UI wording can vary slightly within the locked release.
3. Configure an **OpenAI-API-Compatible** provider with the workspace's
   `compatible-mode/v1` base URL and the Model Studio key. Register
   `qwen3-8b` as chat and `qwen3.7-text-embedding` as embedding, including the
   configured 1,024 dimensions. Use the exact provider-qualified embedding name
   shown by RAGFlow in `RAGFLOW_EMBEDDING_MODEL`.
4. For E3, configure RAGFlow's supported **Tongyi-Qianwen** reranker
   `qwen3-rerank` when it is available for the workspace, and copy its exact
   RAGFlow model identifier to `RAGFLOW_RERANK_ID`. If native provider setup is
   incompatible, use the repository's `bailian_adapter` rerank mode and record
   that fact; do not patch RAGFlow or silently disable reranking.
5. In RAGFlow's API settings, create a public API token. Inject it as
   `RAGFLOW_API_KEY` in the benchmark process. Do not put the value in YAML,
   README, logs, result JSON, or Git.
6. Run `make check`, then `make import`. The importer creates/reuses the named
   dataset through `/api/v1`, uploads only missing documents, synchronizes stable
   metadata, submits parsing, polls with a finite timeout, and persists state
   after each operation.

The default dataset is versioned as `multihop-rag-benchmark-v2`. Each uploaded
text contains searchable title/source/date/category/author/URL headers followed
by the unmodified corpus body, matching MultiHop-RAG's metadata-aware retrieval
representation. Reconciliation checks the exact 609 remote filenames, byte
sizes, parser settings, and provenance metadata; an unexpected or auto-renamed
document fails closed instead of contaminating retrieval.

`make check` is a strict, non-network preflight and exits non-zero unless Python
is 3.10--3.12, Git is at least 2.40, Docker is available, Compose is at least
2.24.4 with a running daemon, the x86_64 machine has at least 4 logical CPUs,
16 GiB RAM and 50 GiB free disk (plus Linux `vm.max_map_count >= 262144`), all
upstream SHAs are clean and locked, both
dataset files match their size/SHA-256 locks, rendered Compose is valid and
safely bound, and live Bailian/RAGFlow/reranker/RAGChecker settings are complete.

RAGFlow's model identifier must match its UI/API value; a Bailian model name by
itself is not always a valid RAGFlow provider-qualified identifier. Changing an
embedding model requires a new dataset name and a clean import state because an
existing index must not mix embedding spaces.

## Dataset and import semantics

The pinned official dataset contains 2,556 questions and 609 corpus documents.
Each question has a gold answer and evidence spanning multiple documents. The
current source does not provide a `query_id`; `MultiHopAdapter` therefore assigns
deterministic IDs from canonical source content rather than list position.
The upstream dataset card identifies the data license as ODC-By; attribution and
the immutable Hugging Face revision are preserved in `upstreams.lock.yaml`.

`make bootstrap` verifies:

- `MultiHopRAG.json`: size `5,171,312`, SHA-256
  `03cfb4926461f868684903aadc8024447bdda5bb3f6804741424cce338515bff`;
- `corpus.json`: size `6,785,567`, SHA-256
  `20b61b5ab84de84a927420c5d265b7ec8d859ae49980699958a787ade9e4d28f`.

Validation checks query/document counts, required values, duplicates, anomalous
records, and the evidence-to-document mapping. Its real findings are written to
`reports/dataset_validation.md`. Import progress is resumable in
`data/state/import_state.json`; failures are written separately. Re-running an
unchanged import reuses the dataset and documents instead of creating duplicates.

## Experiments

| ID | Report label | Context source | Locked retrieval settings |
|---|---|---|---|
| `e0_closed` | Closed-book | none | retrieval disabled |
| `e1_vector` | Vector-oriented baseline | RAGFlow | weight 1.0, threshold 0.2, retrieval top 10 |
| `e2_hybrid` | RAGFlow native hybrid | RAGFlow | weight 0.3, threshold 0.2, retrieval top 10 |
| `e3_reranker` | Native hybrid + qwen3-rerank | RAGFlow then reranker | 64 candidates, reranked top 10 |
| `oracle` | Oracle gold evidence | MultiHop-RAG gold evidence | retrieval bypassed |

E1 is deliberately called **Vector-oriented**, not “dense-only.” In RAGFlow
v0.26.4, setting vector similarity weight to 1 does not prove that lexical
candidate generation has vanished. Likewise, `keyword: false` disables optional
LLM keyword expansion; it does not redefine the core retrieval engine. E2 uses
the locked release's native lexical/vector retrieval behavior, not an assumed
RRF implementation.

All five experiments use the same `qwen3-8b`, prompt version, temperature,
maximum output tokens, question subset, numbered plain-text context format,
24,000-character context budget, embedding model, and RAGChecker judge. Oracle
measures the generator-plus-prompt ceiling under supplied gold evidence; it is
not a retriever result.

Real-RAG artifacts preserve the full ordered Top-10 as
`retrieval_candidates` for MultiHop's @10 metrics. The controlled context
formatter separately selects/clips at most eight entries into
`retrieved_context`; that exact subset is sent to the Generator and RAGChecker.
This prevents retrieval quality from being measured on a generation-truncated
list while keeping the generation context budget fixed.

Configuration is explicit in [`configs/`](configs/). If a parameter changes,
write results to a new run rather than overwriting the baseline.

## Staged execution and cost gate

Paid requests never begin with a full run:

| Stage | Questions | Purpose | Command |
|---|---:|---|---|
| Smoke | 5 | full dataset → retrieval → generation → RAGChecker → report path | `make smoke` |
| Validation | 30 | all five experiments and operational stability | `python -m rag_benchmark.run_all --stage validation` |
| Small | 100 | meaningful five-experiment benchmark | `make benchmark-small` |
| Full | 2,556 | complete benchmark, only after explicit budget approval | `make full` |

Stages are an enforced chain, not interchangeable limits. Each successful stage
writes a SHA-256 completion manifest only after Benchmark, RAGChecker, stability,
and strict reporting finish. The next stage verifies that manifest, every source
artifact, and the shared model/prompt/dataset/source-tree contract before making
an external request. Run Smoke, then Validation, then Small; `make full` accepts
only a matching completed Small stage.

`scripts/run_all.sh` and `scripts/run_all.ps1` default to the smoke stage when no
arguments are supplied. Full execution has a three-part gate: the CLI must pass
`--require-full-approval`, `FULL_BENCHMARK_APPROVED` must equal `true`, and
`FULL_BENCHMARK_BUDGET_CNY` must be the positive amount explicitly approved by
the operator. `make full`
supplies the CLI flag but fails closed until the two non-secret environment
values are explicit:

```bash
export FULL_BENCHMARK_APPROVED=true
export FULL_BENCHMARK_BUDGET_CNY='<approved-cny-amount>'
make full
```

PowerShell uses `$env:FULL_BENCHMARK_APPROVED = "true"` and sets
`$env:FULL_BENCHMARK_BUDGET_CNY` to the approved amount. This value is a
fail-closed authorization record, not a real-time billing meter: RAGFlow does not
expose complete embedding/reranker usage, so the pipeline never claims it can
enforce a precise live cost cutoff. Review the 100-query telemetry and current
official prices before granting approval. Never bypass this guard in automation.

Run one experiment directly, with durable per-query persistence:

```bash
python -m benchmark --experiment e2_hybrid --limit 10
python -m benchmark --experiment e2_hybrid --limit 10 --resume
python -m benchmark --experiment e2_hybrid --start-index 10 --limit 20 --resume
```

The runner supports `--experiment`, `--limit`, `--start-index`, `--resume`, and
`--full`. It appends each completed sample immediately, records finite retry
failures instead of a fake answer, and resumes by sample ID. Network timeouts,
HTTP 429, and retryable 5xx responses use bounded exponential backoff.

## RAGChecker evaluation environment

Keep RAGChecker's older dependency set out of the runner environment. The setup
command creates `.venv-eval` from the hash-bearing `uv.lock`, verifies the
published versions, and installs the pinned spaCy model:

```bash
python -m rag_benchmark.setup_eval
export RAGCHECKER_PYTHON="$PWD/.venv-eval/bin/python"
```

On PowerShell the managed interpreter is `.venv-eval\Scripts\python.exe`.
The runner auto-detects this managed path; set `RAGCHECKER_PYTHON` only for a
different isolated environment. RAGChecker itself is used as the
published `ragchecker==0.1.9` package; the pinned source checkout is read-only.
The adapter exchanges JSON shards with the isolated worker and supplies a finite
retrying Bailian `custom_llm_api_func`. Both claim extraction and checking use
`qwen3.7-plus` at temperature 0.

Run evaluation and reporting separately when needed:

```bash
bash scripts/evaluate.sh
bash scripts/report.sh
```

With no arguments these wrappers select the completed `small` stage, avoiding
accidental cross-stage aggregation. GNU Make uses the same default; override it
explicitly, for example `make evaluate STAGE=validation`.

The evaluator checkpoints shards for resume. A deterministic small subset is
judged repeatedly to produce a stability report; the report records provider,
model, temperature, timestamp, and RAGChecker commit.

## Metrics and their exact meaning

### Retrieval

The MultiHop adapter reproduces the pinned upstream evaluator's supported
metrics: **Hits@4**, **Hits@10**, **MRR@10**, and **MAP@10**. Upstream “Hits” is
query-level success—at least one gold item is found—not the fraction of all gold
evidence recovered. Evidence **Recall@K** is reported only as a clearly labeled
extension when every relevant retrieved chunk can be mapped rigorously to gold
documents/evidence.

### Answer quality

Deterministic answer Exact Match and token F1 complement, but do not replace,
claim-level evaluation. A failed API response is excluded/null and counted as an
error, not scored as an empty generated answer.

### RAGChecker v0.1.9

The integration reads the metrics implemented by the pinned version rather than
copying names from older blog posts:

- overall: `precision`, `recall`, `f1`;
- retriever: `claim_recall`, `context_precision`;
- generator: `context_utilization`, `noise_sensitivity_in_relevant`,
  `noise_sensitivity_in_irrelevant`, `hallucination`, `self_knowledge`, and
  `faithfulness`.

Closed-book has no retrieved context, so context-dependent retriever/generator
metrics are `null`; only meaningful overall answer metrics are requested.

### Performance and usage

Artifacts record retrieval, rerank, generation, RAGChecker, and end-to-end
latency. Reports include P50 and P95; P99 appears only when at least 100 valid
observations exist. These are full-response latencies, not time-to-first-token.
Provider-reported input/output tokens and call counts are aggregated by role.
Anything the public API does not expose remains `null`.

## Cost accounting

[`configs/pricing.yaml`](configs/pricing.yaml) records model, region, currency,
unit, and pricing timestamp. Cost is estimated only when all required token/usage
measurements and a matching official price are available. Otherwise reports show
token/call totals and `null` cost instead of guessing. Always compare the config
against the [live official pricing page](https://help.aliyun.com/en/model-studio/model-pricing)
before approving a paid run; promotions and regional prices can change.

The important multipliers are:

- one generator call per question/experiment;
- RAGChecker claim-extraction and claim-checking calls, which can exceed the
  generator call count;
- embeddings during initial corpus ingestion;
- reranker calls only for E3.

Resume existing artifacts rather than restarting after a transient failure.

## Reports, visualizations, and diagnosis

The strict Small and Full stage runners derive, rather than hand-edit, the
canonical publication bundle:

- `reports/final_report.md`;
- `reports/summary.csv`;
- `reports/results.json`;
- retrieval, answer-quality, Closed/Real/Oracle, and latency figures under
  `reports/figures/`;
- a cost figure only when cost inputs are complete;
- judge-stability and dataset-validation reports.

`make report` is a diagnostic regeneration target for one stage and defaults to
`reports/small/`; it does not label an incomplete input as canonical. Use
`STAGE=validation` (or explicit CLI paths) to inspect another single stage.

The final report records OS/CPU/RAM/Docker/Python, all four commits, model and
region configuration, actual query/document/evidence counts, experiment sample
counts, retrieval and RAGChecker metrics, latency, tokens, cost availability,
and upstream integrity. Secrets are never included.

Bad-case analysis automatically preserves representative cases for:

- A — gold evidence was not retrieved (retrieval failure);
- B — gold evidence was found but the answer was wrong (generator failure);
- C — response claims were unsupported by context (hallucination);
- D — Oracle also failed (generator/reasoning bottleneck);
- E — Closed-book succeeded while real RAG failed (retrieval noise / negative RAG effect).

Each saved case includes the question, gold evidence, retrieved context, gold
answer, generated answer, and diagnosis. No diagnosis is inferred when its
required metric is unavailable.

For regression testing after changing chunking, embedding, weights, top K,
reranker, or prompt:

```bash
make compare BASE=results/baseline-run CANDIDATE=results/candidate-run
```

The machine-readable comparison replaces manual spreadsheet copying.

## Testing and CI

```bash
make test              # offline unit tests only
make test-integration  # live RAGFlow/Bailian/RAGChecker checks
make test-e2e          # one full MultiHop → RAGFlow → Qwen → RAGChecker path
make secrets           # scan tracked and unignored files
make integrity         # verify all pinned upstreams are clean
```

Unit coverage includes MultiHop parsing/evidence mapping, Bailian HTTP behavior,
RAGFlow API adaptation, reranking, RAGChecker conversion/metric parsing, and
resume logic. Integration and E2E tests are marker-separated because they incur
external-service requirements and possibly API cost.

GitHub Actions runs only offline unit tests, Ruff, mypy, and the repository secret
scan on Python 3.10. The workflow receives no external credentials and cannot
start paid calls. Live gates must be run deliberately in the configured operator
environment.

## Repository layout

```text
configs/                 versioned models, experiments, pricing, Compose override
scripts/                 Bash and PowerShell thin wrappers
src/rag_benchmark/       adapters, importer, runner, evaluation, reporting
tests/                   offline, integration, and E2E tests
data/raw/                checksummed downloaded data (gitignored)
data/state/              idempotent import state (gitignored)
results/                 durable per-query artifacts (gitignored by default)
reports/                 generated human/machine-readable summaries
../external/             detached, read-only upstream checkouts
upstreams.lock.yaml      immutable upstream/data lock
```

## Security and publication gate

- `.env`, runtime results, upstream checkouts, and import state are gitignored.
- Secrets are read from process environment variables and redacted from errors;
  no key is written to config, logs, result JSON, or documentation.
- `make secrets` scans tracked and unignored files for API keys and private keys.
- Import and retrieval use only RAGFlow's public API.
- Retries are finite; API failures never receive a default answer.
- Upstream repositories must be clean at bootstrap and immediately before push.

A release/push is valid only after Smoke, 100-query Small Benchmark, RAGChecker,
report generation, offline and live tests, secret scan, upstream integrity, and
Git diff review all pass. Full 2,556-query completion is optional and
budget-gated; it must never be implied by a smaller run.

## Troubleshooting

**Docker command works but RAGFlow does not start.** Confirm Docker Desktop/Engine
is running with `docker info`, inspect `docker compose ps` and logs in the pinned
`../external/ragflow/docker` checkout, and ensure ports 80 and 9380 are free. The
integration override publishes only those two RAGFlow endpoints on
`127.0.0.1`; infrastructure services and HTTPS 443 are not host-published.

**Safe Compose project migration.** Older checkouts used Compose's implicit
project name `docker`. `make start` now refuses to start a second isolated stack
while legacy-project containers exist, so it cannot silently create empty new
volumes beside existing data. Inspect the legacy stack and its `docker_*` named
volumes, stop it with the exact legacy Compose files (never `down -v`), and copy or
rename persistent volumes deliberately before retrying. This repository never
deletes, moves, or rewrites legacy volumes automatically.

**The UI opens but public API calls return 401/403.** A UI login session is not a
public API token. Create a RAGFlow API token and export `RAGFLOW_API_KEY` into the
same shell that runs the benchmark. Do not print it while debugging.

**RAGFlow rejects an embedding or reranker model.** Confirm the model is callable
in the selected Model Studio workspace, the provider base uses the same region,
the provider-qualified model ID exactly matches RAGFlow, and embedding dimension
is 1,024. If the embedding changes, use a new dataset name and report the change.
Never patch the upstream provider registry.

**Reranker metrics are absent.** E3 must have a real `RAGFLOW_RERANK_ID` for
`ragflow_native`, or be explicitly configured for `bailian_adapter`. The runner
must fail rather than silently execute E2 under the E3 label.

**Import remains pending.** Inspect the persisted import/failure reports and
RAGFlow parse status. Re-run the importer to resume. Increase the finite poll
timeout only after verifying parsing is still making progress; do not delete
RAGFlow storage or upstream files as a first response.

**HTTP 429, 5xx, or network interruption.** The clients retry with bounded
exponential backoff. Re-run with `--resume`; completed sample IDs are skipped.
Repeated terminal failures remain explicit error artifacts.

**RAGChecker cannot import or reports the wrong version.** Point
`RAGCHECKER_PYTHON` at `.venv-eval`, verify `ragchecker==0.1.9`, and install the
spaCy model in that environment. Do not install all three upstream requirement
files into the runner environment.

**A metric is `null`.** Check the sample error and metric-availability metadata.
`null` can be the correct value for closed-book context metrics, a public API
that omits usage, too few latency observations for P99, or incomplete cost data.
Do not replace it with zero.

**Upstream integrity fails.** Stop. Do not commit or push. Inspect the reported
checkout and redesign the integration through an adapter. Upstream source,
requirements, Dockerfiles, Compose files, and evaluators are not patch targets.

## Primary upstream references

- [RAGFlow v0.26.4 source and official Docker deployment](https://github.com/infiniflow/ragflow/tree/v0.26.4)
- [RAGFlow public HTTP API reference](https://ragflow.io/docs/dev/http_api_reference)
- [MultiHop-RAG dataset and evaluation](https://github.com/yixuantt/MultiHop-RAG)
- [Pinned MultiHop-RAG dataset](https://huggingface.co/datasets/yixuantt/MultiHopRAG/tree/71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82)
- [RAGChecker v0.1.9 metrics and API](https://github.com/amazon-science/RAGChecker/tree/v0.1.9)
