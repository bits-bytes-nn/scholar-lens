# Security policy

## Reporting a vulnerability

Report a vulnerability privately. If GitHub's private vulnerability reporting is enabled on this repository, use it (**Security** > **Advisories** > **Report a vulnerability**). Otherwise open an issue that asks for a private contact and contains no details of the vulnerability; the details follow once a private channel is agreed.

Include what is affected (a command, a module, the deployed stack), how to reproduce it, and the impact you expect. You will get an answer as soon as the maintainer can look at it; a fix is released on `main` and noted in [CHANGELOG.md](./CHANGELOG.md).

## Scope

In scope: this repository's code, the CDK stacks it deploys (`scripts/deploy_infra.py`), and how it handles untrusted input (fetched pages and PDFs, model output, blog content): for example SSRF past the URL guard, prompt injection that escapes its fences, secrets written to logs or posts, or IAM permissions wider than documented.

Out of scope: vulnerabilities in third-party packages or services (report them upstream; `pip-audit` runs in CI) and issues that need an already compromised AWS account or GitHub token.

## Supported versions

Only the latest `main` is supported.
