"""Whether the deployed Batch image is the checkout's: read-only.

    poetry run python scripts/deployed_revision.py

Prints one JSON object, ``{"deployed": ..., "source": ..., "current": ...}``:
the revision the active job definition's image was built from (its
``SCHOLAR_LENS_REVISION``) and the last commit of this checkout that changed
the image's sources (``deploy_infra.IMAGE_SOURCES``, as a deploy computes it).
Exits 1 when they differ: commits on the image's sources, such as a security
fix in ``poetry.lock``, reach Batch only with ``cdk deploy --all``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).parent.parent))
from scholar_lens.domain.constants import EnvVars, SSMParams
from scholar_lens.domain.jobs import ssm_base
from scripts.deploy_infra import (
    IMAGE_SOURCES,
    _git,
    deploy_config,
    deploy_session,
)

REPO = Path(__file__).parent.parent


def deployed_revision(ssm: Any, batch: Any, project_name: str, stage: str) -> str:
    """The revision baked into the job definition jobs are submitted with
    (the parameter names it; a submit by name takes its latest active
    revision): "" when there is none or it carries no revision."""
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
        return ""
    environment = definitions[-1].get("containerProperties", {}).get("environment", [])
    return next(
        (e["value"] for e in environment if e["name"] == EnvVars.REVISION.value), ""
    )


def source_head(repo: Path) -> str:
    """The last commit that changed the image's sources, abbreviated as the
    deploy abbreviates it."""
    return _git(repo, "log", "-1", "--format=%h", "--abbrev=12", "--", *IMAGE_SOURCES)


def main() -> int:
    config = deploy_config()
    session = deploy_session(config)
    resources = config.resources
    deployed = deployed_revision(
        session.client("ssm"),
        session.client("batch"),
        resources.project_name,
        resources.stage,
    )
    source = source_head(REPO)
    # A "+dirty" image holds uncommitted sources: not the checkout's.
    current = deployed == source
    json.dump({"deployed": deployed, "source": source, "current": current}, sys.stdout)
    print()
    return 0 if current else 1


if __name__ == "__main__":
    raise SystemExit(main())
