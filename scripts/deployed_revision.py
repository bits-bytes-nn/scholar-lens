"""Whether Batch runs the checkout's image and config: read-only.

    poetry run python scripts/deployed_revision.py

Prints one JSON object::

    {"deployed": ..., "source": ..., "deployed_config": ..., "config": ...,
     "current": ...}

``deployed`` is the revision the active job definition's image was built from
(its ``SCHOLAR_LENS_REVISION``), ``source`` the last commit of this checkout
that changed the image's sources (``deploy_infra.IMAGE_SOURCES``, as a deploy
computes it); ``deployed_config`` and ``config`` are the digests of the baked-in
``config.yaml`` and the checkout's (``SCHOLAR_LENS_CONFIG_SHA``). Exits 1 when
either pair differs: commits on the image's sources, such as a security fix in
``poetry.lock``, and edits of ``config.yaml`` reach Batch only with
``cdk deploy --all``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).parent.parent))
from scholar_lens.configs.config import CONFIG_PATH
from scholar_lens.domain.constants import EnvVars, SSMParams
from scholar_lens.domain.jobs import ssm_base
from scripts.deploy_infra import (
    IMAGE_SOURCES,
    _git,
    config_digest,
    deploy_config,
    deploy_session,
)

REPO = Path(__file__).parent.parent


def deployed_environment(
    ssm: Any, batch: Any, project_name: str, stage: str
) -> dict[str, str]:
    """The environment of the job definition jobs are submitted with (the
    parameter names it; a submit by name takes its latest active revision):
    empty when there is none."""
    name = f"{ssm_base(project_name, stage)}/{SSMParams.BATCH_JOB_DEFINITION.value}"
    definition = ssm.get_parameter(Name=name)["Parameter"]["Value"]
    if ":" in definition:  # an ARN or name:revision
        found = batch.describe_job_definitions(jobDefinitions=[definition])
    else:
        found = batch.describe_job_definitions(
            jobDefinitionName=definition, status="ACTIVE"
        )
    definitions = sorted(found["jobDefinitions"], key=lambda d: d.get("revision", 0))
    if not definitions:
        return {}
    environment = definitions[-1].get("containerProperties", {}).get("environment", [])
    return {e["name"]: e["value"] for e in environment}


def source_head(repo: Path) -> str:
    """The last commit that changed the image's sources, abbreviated as the
    deploy abbreviates it."""
    return _git(repo, "log", "-1", "--format=%h", "--abbrev=12", "--", *IMAGE_SOURCES)


def main() -> int:
    config = deploy_config()
    session = deploy_session(config)
    resources = config.resources
    environment = deployed_environment(
        session.client("ssm"),
        session.client("batch"),
        resources.project_name,
        resources.stage,
    )
    report = {
        "deployed": environment.get(EnvVars.REVISION.value, ""),
        "source": source_head(REPO),
        "deployed_config": environment.get(EnvVars.CONFIG_DIGEST.value, ""),
        "config": config_digest(CONFIG_PATH),
    }
    # A "+dirty" image holds uncommitted sources: not the checkout's.
    current = (
        report["deployed"] == report["source"]
        and report["deployed_config"] == report["config"]
    )
    json.dump({**report, "current": current}, sys.stdout)
    print()
    return 0 if current else 1


if __name__ == "__main__":
    raise SystemExit(main())
