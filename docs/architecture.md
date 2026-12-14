# Architecture

A short English overview. The maintainer's design notes are in Korean and go into every stage and rule: [design.md](./design.md) (the current behaviour, with `file::symbol` references), [engine.md](./engine.md) (the evidence-ledger engine and the layering), [writing-principles.md](./writing-principles.md) and the [ADRs](./adr/). Setup is in [getting-started.md](./getting-started.md), every CLI option in [usage.md](./usage.md).

## What runs

Four artifacts: a paper **review**, a paper **summary**, a **tech guide** from documentation URLs, and a **survey** of a topic's papers in two stages (`survey plan` writes an editable plan, `survey write` the post). Every run, local or on AWS Batch, takes the same path:

```
CLI (local) ─┐
             ├─ JobRequest ─ entrypoints/runtime.py::run_job
Batch worker ┘        │
                      ├─ bootstrap.py::run_use_case        builds the adapters from config.yaml
                      │     └─ application/use_cases/<command>.py   gather -> write -> format
                      ├─ application/run.py::publish_artifact
                      │     └─ adapters/github/publisher.py::Publisher
                      │           normalize -> localize images -> validate -> save -> S3 -> PR
                      └─ metrics, SNS notification, result manifest (S3)
```

A run prints one `JobResult` JSON object and exits with a documented code ([usage.md](./usage.md#resume-and-publish)).

## Two writing engines

- **Evidence-ledger engine** (`application/post_engine.py`, driven by a declarative `PostSpec` per kind in `domain/specs/`): reading agents record evidence from each source, quoted verbatim and checked in code; an outline assigns each fact to one section; each section is drafted from its evidence and claim-checked sentence by sentence; whole-post checks (consistency, repetition, coverage, runnable code) follow, then the TL;DR, closing and description. Each stage is checkpointed under a hash of its inputs, so a rerun resumes. Guides and surveys always use it; reviews and summaries with `engine: evidence`.
- **Sections engine** (`sections_engine/`, the default for reviews and summaries): plans the paper's coverage, writes and scores each section against its brief, edits the whole article and finalizes it. ADR 0004 explains why both are kept.

Prompts are composed from shared rule blocks in `domain/prompts/rules.py`. The Korean style and naturalness blocks apply only when `output_language` is Korean (`rules.for_language`).

## Layers

Dependencies point downward only; `lint-imports` enforces the contracts in `pyproject.toml`.

| Layer | Holds | May import |
| --- | --- | --- |
| entrypoints (`cli.py`, `entrypoints/`) | argument parsing, the Batch worker, the run lifecycle | every layer but the sections engine (reached through `bootstrap.py`); no SDK directly |
| composition root (`bootstrap.py`) | wiring the adapters and engines from the configuration | every layer, the sections engine included; no SDK directly |
| configuration (`configs/`) | the `config.yaml` schema and loader | domain, adapters (no SDK directly, no sections engine) |
| application (`application/`) | use cases, the engines, `ports.py` | domain only; `ports.py` imports no other application module |
| adapters (`adapters/`) | Bedrock, AWS, GitHub, document parsing, scholarly APIs, web research | domain, application ports, the SDKs |
| sections engine (`sections_engine/`) | the default paper engine | domain, application ports, adapters, the SDKs |
| domain (`domain/`) | models, blog rules, validation, Markdown and math normalization, prompt text | nothing else, no SDK |

Only the entrypoints and `bootstrap.py` read `scholar_lens/configs`; other layers get values as arguments. "No SDK directly" means through an adapter only (boto3, LangChain, Strands, httpx and the other packages listed in the contract).

## The blog contract

A blog's rules are data: its `_data/post_conventions.yml` (types, topics and covers, controlled tags, languages, MathJax macros, title limits), read from the blog's base branch at the start of a run and again before publishing. `assets/post_conventions.yml` is the reference spec, the reference blog's file and the example to copy. `domain/validation.py` checks every post against the spec plus the Markdown rules kramdown and MathJax need (`$$` math only, table shape, headings, links, images); an error rejects the post (saved as `*.rejected.md`), a warning goes to the PR checklist. The publisher writes `_posts/<date>-<slug>.md` and flat `assets/images/<slug>-<n>.<ext>` on a branch fixed per artifact and opens or updates one pull request.

## AWS

`scripts/deploy_infra.py` (CDK, Python) deploys two stacks per `stage`:

- `PaperReview<Stage>Stack` in `resources.default_region_name`: an on-demand Batch compute environment, queue and job definition (8 GiB, 3 h, retried only when the host is lost), the job image (built from this checkout, `config.yaml` baked in), the job role (Bedrock in the configured regions, S3 under the prefix, SSM, AgentCore), SNS notifications, EventBridge failure rules, CloudWatch alarms (including an hourly cost alarm), SSM parameters, and a VPC with one NAT gateway unless `vpc_id`/`subnet_ids` are given.
- `ScholarLensBedrockProfiles<Stage>Stack` in `resources.bedrock_region_name`: application inference profiles per artifact kind and model, tagged for cost allocation.

Secrets live in SSM SecureString parameters under `/<project_name>/<stage>/`, written by `scripts/put_secrets.py`. Runs store posts, evidence caches, checkpoints, progress and result manifests in the configured S3 bucket. Diagrams: [pipeline](./diagrams/pipeline.png), [AWS architecture](./diagrams/aws-architecture.png).

## Tests and CI

`scripts/check.sh` runs what CI runs: ruff, black, mypy (strict for domain and application), the import contracts and pytest with a coverage gate, all without AWS or network. CI adds pip-audit, a Docker build with an import smoke test, and a CDK synth with a fake account. Post quality is measured separately with the harness in [eval/](../eval/README.md).
