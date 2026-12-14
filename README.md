<div align="center">

# Scholar-Lens

**Turn AI/ML papers and documentation into blog-ready posts: in-depth reviews, concise summaries, hands-on technical guides, and surveys of a research topic's papers.**

Runs locally or on AWS Batch in your own AWS account, driven by a CLI that people and coding agents share, and publishes to your own Jekyll blog. Powered by Claude on Amazon Bedrock.

[![CI](https://github.com/bits-bytes-nn/scholar-lens/actions/workflows/ci.yml/badge.svg)](https://github.com/bits-bytes-nn/scholar-lens/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![AWS CDK](https://img.shields.io/badge/IaC-AWS%20CDK-orange)
![Bedrock](https://img.shields.io/badge/LLM-Amazon%20Bedrock%20(Claude)-green)

[Getting started](./docs/getting-started.md) · [Architecture](./docs/architecture.md) · [한국어 README](./README.ko.md)

![Sample](./assets/sample.png)

</div>

## What it does

| Artifact | Input | Output |
| --- | --- | --- |
| **Review** | arXiv id or paper PDF URL, optional code repos | A section-by-section review for data scientists and ML engineers: TL;DR, intuition before math, worked examples, figures, limitations |
| **Summary** | arXiv id or paper PDF URL | A TL;DR and five short sections: background, method, implementation, results, significance and limits |
| **Tech guide** | Documentation URLs, optional reference material | A grounded guide to usage, internals and architecture, and fitting the tool into a larger system |
| **Paper survey** | A research topic, then the edited plan | `survey plan`: an editable list of the topic's major papers by lineage. `survey write`: a long-form survey with figures, equations, a timeline and a comparison table |

Every post is Jekyll Markdown in your blog's conventions (its `_data/post_conventions.yml`; [`assets/post_conventions.yml`](./assets/post_conventions.yml) is the reference to copy) and is checked before it is saved: a post that breaks a rule is rejected, not published. Posts go to a local file, optionally S3 and a pull request on the blog repository.

## How it works

![Generation pipelines](./docs/diagrams/pipeline.png)

Guides, surveys and (optionally) reviews and summaries are written by one evidence-ledger engine:

1. Reading agents record evidence from each source, quoted verbatim and checked in code.
2. An outline gives each fact to one section, in the post kind's order.
3. Each section is drafted from its evidence and checked claim by claim; unsupported sentences are fixed or cut.
4. Whole-post checks (consistency, repetition, coverage, code that runs as pasted), then the TL;DR, closing and description.

Reviews and summaries can also use the sections engine (the default), which plans the paper's coverage and writes and revises each section from its brief. Publishing normalizes math and Markdown, copies the paper's own figures, runs the blog-conventions gate and opens a PR on a fixed branch per post.

![AWS architecture](./docs/diagrams/aws-architecture.png)

[docs/architecture.md](./docs/architecture.md) gives the overview and [docs/usage.md](./docs/usage.md) every CLI option. The maintainer's design notes are in Korean: [docs/design.md](./docs/design.md) describes every stage and rule, [docs/engine.md](./docs/engine.md) the engine, [docs/writing-principles.md](./docs/writing-principles.md) the writing principles every post follows.

## Quick start

[docs/getting-started.md](./docs/getting-started.md) walks through the whole setup from zero: AWS regions and Bedrock model access, the S3 bucket, preparing your blog, the GitHub token, deploying and costs. The short version:

- Python 3.12+ and [Poetry](https://python-poetry.org/)
- An AWS profile with Bedrock access to the configured Claude models
- `UPSTAGE_API_KEY` for PDF parsing ([Upstage Document Parse](https://www.upstage.ai/), a paid third-party service; an arXiv paper with an HTML version needs none)
- Guide web research searches with AgentCore Web Search (the run's AWS credentials, `tech_guide.web_search_region`) and falls back to Tavily or Brave when `TAVILY_API_KEY` or `BRAVE_API_KEY` is set (`tech_guide.web_search`)
- Optional: `GITHUB_TOKEN` (blog PRs), `CROSSREF_MAILTO`, `OPENALEX_API_KEY`, `SEMANTIC_SCHOLAR_API_KEY` (citation lookups)

```bash
git clone https://github.com/bits-bytes-nn/scholar-lens.git && cd scholar-lens
poetry install --with dev
cp scholar_lens/configs/config-template.yaml scholar_lens/configs/config.yaml   # edit it
cp .env.template .env                                                           # fill in keys
poetry run python -m scholar_lens summarize 2106.09685 --no-pr
```

## Usage

```bash
poetry run python -m scholar_lens review 2106.09685 --repo-url "https://github.com/microsoft/LoRA"
poetry run python -m scholar_lens summarize "https://openreview.net/pdf?id=nZeVKeeFYf9" --no-pr
poetry run python -m scholar_lens guide "https://docs.vllm.ai/en/latest/getting_started/quickstart.html" \
  --reference "https://arxiv.org/abs/2309.06180"
poetry run python -m scholar_lens survey plan "preference optimization for LLM alignment" --paper 2305.18290
poetry run python -m scholar_lens survey write --plan papers/survey-<slug>/plan.json
poetry run python -m scholar_lens review 2106.09685 --remote     # run on AWS Batch
poetry run python -m scholar_lens status <job-id> --wait
poetry run python -m scholar_lens publish papers/<dir>/<post>.rejected.md   # after editing a rejected post
```

- Each command prints one JSON result on stdout; logs go to stderr.
- `--no-pr` saves the post without opening a PR; `--remote` submits the run to AWS Batch.
- With the evidence engines (guides, surveys, and reviews or summaries on `engine: evidence`), a rerun with the same inputs resumes from the stages it saved; `--fresh` recomputes everything. The default sections engine for reviews and summaries saves no stages, so a rerun (or a Batch retry after a lost host) repeats the whole run.
- Quote URLs: in zsh an unquoted `?` is a glob.

[docs/usage.md](./docs/usage.md) lists every option, the survey plan format, resuming and republishing, exit codes and configuration keys.

Any agent that can run shell commands can drive the same CLI (one JSON result per command, documented exit codes). An agent skill is optional; the maintainer's is not part of this repository.

## Configuration

`scholar_lens/configs/config.yaml` (gitignored) is validated strictly, and the template lists every key with its default. The ones you usually set:

- `resources`: AWS profile, Bedrock region, S3 bucket, notification email
- `resources.github`: blog repository, branch prefix, `author_email` (needed to regenerate a published post in place). The blog needs its own `_data/post_conventions.yml` ([getting started](./docs/getting-started.md#4-prepare-your-blog))
- Model ids, thinking effort and the cost caps: a ceiling on each run's estimated cost, checked after every call of an evidence-engine run and before each writing call of a sections-engine run, whose paper reading runs before the first check (`explanation.max_cost_usd` $40, `summary.max_cost_usd` $12, `tech_guide.max_cost_usd` $60, `survey.write_max_cost_usd` $60; `--max-cost-usd` for one run) and token caps (`max_total_tokens`: sections-engine reviews 8M and summaries 1M; `survey.max_total_tokens` 0.3M for a survey plan, which skips its repair round past it and stops past 1.5x). Details: [usage.md](./docs/usage.md#configuration)
- `explanation.engine`, `summary.engine`: `sections` (default) or `evidence`
- `output_language` (default `Korean`)

## Deploy to AWS

Needs Node.js, Docker, the AWS CDK CLI and an existing S3 bucket named in `resources.s3_bucket_name`:

```bash
cdk bootstrap aws://<account-id>/<default_region_name> aws://<account-id>/<bedrock_region_name> --profile <profile_name>
cdk deploy --all --profile <profile_name>
poetry run python scripts/put_secrets.py     # .env secrets to SSM
```

The two stacks are named by `stage` only, so an account and region pair holds one deployment per stage.

Batch jobs use the `config.yaml` baked into the image at the last deploy; redeploy after editing it. A deploy refuses uncommitted changes to what the image ships (code, lock, Dockerfile) and stamps the last commit that changed what the image ships; job results carry it as `revision`. See [docs/usage.md](./docs/usage.md#deploy-to-aws) for tracing, alarms and the stack.

## Development

```bash
scripts/check.sh                  # what CI runs: lint, types, layer contracts, tests (no AWS or network)
scripts/check.sh lint             # ruff, black, mypy (strict for domain and application), lint-imports
scripts/check.sh test -x          # pytest with the coverage gate; extra arguments go to pytest
```

CI runs the same script, plus pip-audit, a CDK synth check and a Docker build. Changes are listed in [CHANGELOG.md](./CHANGELOG.md); see [CONTRIBUTING.md](./CONTRIBUTING.md) and, for vulnerabilities, [SECURITY.md](./SECURITY.md).

## License

MIT, see [LICENSE](./LICENSE). PyMuPDF, a runtime dependency in the job image, is AGPL-3.0 or commercially licensed: see [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md) before distributing the image.
