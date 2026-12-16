# Getting started

From an empty AWS account and a Jekyll blog to a first generated post, locally and on AWS Batch. The [README](../README.md) has the short version, [usage.md](./usage.md) every option, and [architecture.md](./architecture.md) how the pieces fit.

Scholar-Lens was built for one blog, [bits-bytes-nn.github.io](https://github.com/bits-bytes-nn/bits-bytes-nn.github.io) (the reference blog, itself forkable). Nothing in the code is tied to it: your blog's rules come from a file in your blog, and the AWS resources from your own `config.yaml`.

## 1. AWS account, regions and Bedrock models

You need an AWS account and two regions, set explicitly in `config.yaml` (step 3):

- `resources.default_region_name` (template: `ap-northeast-2`): where the S3 bucket, the Batch stack and SSM parameters live.
- `resources.bedrock_region_name` (template: `us-west-2`): where Bedrock is called. Models are called through a `global.` cross-region inference profile when one exists, else the regional one (`us.`, `eu.`, `apac.`), else the base id; the run lists the inference profiles first (`bedrock:ListInferenceProfiles`), and a denied listing stops it.

The default models (`scholar_lens/configs/config-template.yaml`) are:

| Model id | Used for |
| --- | --- |
| `anthropic.claude-opus-5-5` | planning, writing, evaluation and finalization |
| `anthropic.claude-sonnet-5-5` | reading agents, citation extraction, survey scope and evidence cards |
| `anthropic.claude-haiku-5-5` | figure analysis, attribute extraction, code analysis, citation summaries, source relevance |
| `amazon.titan-embed-text-v2:0` | the code index of a review with `--repo-url` (sections engine only) |

Make sure the account can invoke each of them in the Bedrock region (Bedrock console, model access; Anthropic models ask for use-case details once per account). Any other model in `LanguageModelId` (`scholar_lens/domain/constants.py`) can replace one in `config.yaml`.

Guides search the web with AgentCore Web Search in `tech_guide.web_search_region` (template: `ap-northeast-1`; pick a region that offers it). It needs no key; Tavily and Brave are optional fallbacks (`TAVILY_API_KEY`, `BRAVE_API_KEY`).

## 2. S3 bucket

Create a bucket in the default region (the stack does not create one) and name it in `resources.s3_bucket_name`. Runs write under `resources.s3_prefix` (default `scholar-lens`): posts, rejected posts, the evidence cache, stage checkpoints, result manifests and the optional translation guideline. A local run works without a bucket; Batch and `cdk deploy` need one. A dedicated bucket is best: the job role may list the whole bucket.

## 3. Local install and a first run without a blog

```bash
git clone https://github.com/<you>/scholar-lens.git && cd scholar-lens
poetry install --with dev
cp scholar_lens/configs/config-template.yaml scholar_lens/configs/config.yaml
cp .env.template .env
```

In `config.yaml` set at least `resources.profile_name` (your AWS profile), the two regions and, if you have it, `s3_bucket_name`; leave `resources.github.enabled: false` for now. Set `output_language` (default `Korean`; a name such as `English`, or a code such as `en` or `en-US`, which becomes the name; a Chinese tag such as `zh-TW` stays as written, as it picks the script) to your blog's site language, the first of the spec's `languages`; region tags compare by language (`en-US` is English). A language outside the known list (`LANGUAGE_CODES` in `scholar_lens/domain/conventions.py`) is not checked against the spec. With GitHub enabled a mismatch stops the run before any model call, because the validator judges every post as written in the site language. In this first run without GitHub the reference spec's site language is `ko`, so another language only logs a warning and the run goes on (the validator then reads the post as Korean, so expect warnings such as "image alt text is not Korean"); set up your own spec in step 4 before publishing. In `.env` set `UPSTAGE_API_KEY` if you will read PDFs (below). Then:

```bash
poetry run python -m scholar_lens summarize 2106.09685 --no-pr
```

The command prints one JSON result; `markdown_path` is the generated post, and `estimated_cost_usd` what it cost at list prices. `--no-pr` saves the post without opening a pull request.

PDF parsing: an arXiv paper with an HTML version is read from that HTML. Any other paper (a PDF URL, an arXiv paper without HTML, `--parse-pdf`) is parsed by [Upstage Document Parse](https://www.upstage.ai/), a paid third-party service that receives the PDF; it needs `UPSTAGE_API_KEY`, and PyMuPDF only covers a failed Upstage call.

Without GitHub, posts follow the reference spec `assets/post_conventions.yml` (the reference blog's categories, topics, covers and tags; the test suite checks against it, so leave it as is). For your own blog's rules, copy it into your blog as in step 4 and enable GitHub.

## 4. Prepare your blog

The contract between Scholar-Lens and a Jekyll blog is small:

- **Posts** go to `_posts/YYYY-MM-DD-<slug>.md` (directly in `_posts/`) with `layout: post`, so the blog needs a `post` layout.
- **Images** go flat to `assets/images/<slug>-<n>.<ext>`, referenced by absolute path (`/assets/images/...`).
- **Front matter** the generator writes: `layout`, `title`, `seo_title` (when the page title would be too long), `subtitle` (paper posts), `date` (UTC), `modified` (a replaced post), `paper_author` and `paper_doi` (paper posts), `description`, `categories` (`[<type>, <topic>]`), `tags`, `cover`, `use_math` (when the post has math), and `lang` / `translation_id` (kept from a published translation). Your layout decides what to show; keys it ignores do no harm.
- **Markdown** is kramdown (GitHub Pages' default; the reference blog uses `input: GFM`). **Math** is written only as `$$...$$`, inline and display; with kramdown's `math_engine: mathjax` it becomes `\(...\)` and `\[...\]`, so load MathJax 3 with those delimiters on pages with `use_math: true`.
- **Post conventions**: copy [`assets/post_conventions.yml`](../assets/post_conventions.yml) to `_data/post_conventions.yml` in your blog and edit it. This file governs every generated post:
  - `types`: the `categories[0]` values. It must list the four labels in `resources.github` (`review_category`, `summary_category`, `tech_guide_category`, `survey_category`; defaults `Paper Reviews`, `Paper Summaries`, `Tech Guides`, `Paper Surveys`) or rename those in `config.yaml`. `paper: true` marks the paper types; `title_suffix` is what your `<title>` appends per language, if anything.
  - `topics`: the `categories[1]` values with their cover images, which must exist in the blog (a post with no cover gets `/assets/images/default.jpg`).
  - `tags.controlled`: the topic tags a post may reuse; `tags.aliases` retired spellings.
  - `languages` (required, at least one): the `lang` values, your site's language first (a post without `lang` is in it, and `output_language` must be this language); a translation of `<id>.md` is `<id>-<lang>.md`.
  - `math.defined_macros`: the MathJax macros your blog defines beyond the standard set.
  - `forbidden_keys`, `seo_title_max_length`, `seo_title_min_length`.
  - `prose` is read by the reference blog's own lint only: Scholar-Lens's validator does not read it, and its Korean prose checks are built in and match Korean text only.

With GitHub enabled, a run reads this file from the blog's `base_branch` and never falls back to the reference spec: a blog without the file is a setup error, and a blog that cannot be read stops the run too, after three tries for a transient failure (connection, timeout, 429, 5xx) or at once for a 401 or 403 (the message says whether the token is missing or the API rate limit is used up; else check the token and `repo_name`); both say so before any model call. Runs with GitHub disabled use the reference spec. Your blog's own CI can lint posts against the same file, as the reference blog does (`script/lint-posts.rb`).

Then set `resources.github` in `config.yaml`: `enabled: true`, `repo_name` (`owner/name`), `base_branch`, `branch_prefix` and `author_email` (the commit identity of generated posts, required when GitHub is enabled: without it a rerun cannot find the post its branch published). It may be your own: the tool marks its commits with a `Scholar-Lens-Artifact:` trailer, so a fix you push to its branch is still listed as a hand edit when the post is regenerated.

Merge the tool's pull requests with a merge commit. A squash or rebase merge rewrites its commits, so a later regeneration can no longer tell them apart and lists every commit to the post as a hand edit.

## 5. GitHub token

`GITHUB_TOKEN` (in `.env`) is used to read the blog (its conventions and the front matter of its posts) and to open the post's pull request: the publisher writes Git blobs, trees and commits, creates or force-updates its branch ref, and creates or edits the pull request. A fine-grained token scoped to the blog repository needs:

- Contents: read and write
- Pull requests: read and write
- Metadata: read (granted by default)

A classic token needs `repo` (or `public_repo` for a public blog). Without a token, a run that would open a PR stops before any model call. A `--no-pr` run can read a public blog without one, but GitHub allows 60 unauthenticated requests an hour and reading the blog's posts takes one request per post, so set a token anyway.

## 6. Deploy to AWS Batch

Needs Node.js, Docker and the AWS CDK CLI. The CDK app (`scripts/deploy_infra.py`) deploys two stacks:

- `PaperReview<Stage>Stack` in `default_region_name`: the Batch compute environment, queue and job definition, the image, the job role, SNS notifications, alarms, SSM parameters and (unless you give `vpc_id` and `subnet_ids`) a VPC with one NAT gateway.
- `ScholarLensBedrockProfiles<Stage>Stack` in `bedrock_region_name`: application inference profiles per artifact kind and model, for cost allocation.

Bootstrap both regions once, then deploy with the same profile as `resources.profile_name`:

```bash
cdk bootstrap aws://<account-id>/<default_region_name> aws://<account-id>/<bedrock_region_name> --profile <profile_name>
cdk deploy --all --profile <profile_name>
```

The stack names carry only the stage (`dev` or `prod`), not `project_name`: one account and region pair holds one deployment per `stage`. Use another account (or the other stage) for a second deployment.

The image bakes in `config.yaml` and `assets/post_conventions.yml` as of the deploy; re-run `cdk deploy --all` after editing them. The deploy refuses uncommitted changes to what the image ships (on `dev`, `SCHOLAR_LENS_ALLOW_DIRTY_DEPLOY=1` overrides), and a `prod` deploy needs HEAD to be the tip of your remote's default branch (usually `main`). Details: [usage.md](./usage.md#deploy-to-aws).

## 7. Secrets

Batch jobs read their secrets from SSM SecureString parameters under `/<project_name>/<stage>/`. After the first deploy, and whenever a key changes, write the ones set in `.env`:

```bash
poetry run python scripts/put_secrets.py                 # every secret that is set
poetry run python scripts/put_secrets.py github-token    # only this one
```

## 8. First remote run

```bash
poetry run python -m scholar_lens review 2106.09685 --remote
poetry run python -m scholar_lens status <job-id> --wait
```

`status` shows the Batch state, the job's log stream and, when it finished, the stored result: the post's S3 copy and, with GitHub enabled, the pull request. The local credentials need the permissions in [usage.md](./usage.md#local-aws-permissions).

## 9. What a run costs

Each artifact has a hard ceiling on its estimated model cost (list prices; `max_cost_usd`): review $40, summary $12, guide $60, survey write $60. The maintainer's Batch runs with the default models (2026-10 to 2026-11, from their result manifests; [eval/RESULTS.md](../eval/RESULTS.md)) cost about $0.3–1 for a summary (the claim check on by default since 2026-11-18 adds up to about $0.6; one run measured after it), $6–16 for a review, $16–19 for a guide and $15–19 for a survey; yours vary with the paper and the settings. This section is the one place these figures are kept. On top of the models:

- Upstage Document Parse, billed by Upstage, for PDFs it parses.
- AgentCore Web Search: 5,000 free queries a month per organization, then charged per query.
- The AWS stack: on-demand Batch instances while a job runs, the NAT gateway of the stack's VPC (billed hourly while deployed; give `vpc_id` and `subnet_ids` to use your own), S3, CloudWatch and SNS.

Local runs send no CloudWatch metrics; read `estimated_cost_usd` in the printed result. `poetry run python -m scholar_lens costs --since <YYYY-MM-DD>` sums Batch runs ([usage.md](./usage.md)).

## 10. Optional: a translation guideline

Posts in a language other than English can follow your preferred renderings of technical terms. Put a JSON list of objects at `assets/translation_guideline.json` (gitignored), or at `<s3_prefix>/translation_guideline/translation_guideline.json` in the bucket for Batch runs. Each object is shown to the planning and writing models as is; [`assets/translation_guideline.example.json`](../assets/translation_guideline.example.json) shows the shape the maintainer uses (`original`, `translated`, `context`). Without the file, runs go on without it.

## 11. Optional: agents

Any agent that can run a shell command can drive the same CLI: every command prints one JSON result and documented exit codes. The maintainer's agent skill is not part of this repository and is not needed.
