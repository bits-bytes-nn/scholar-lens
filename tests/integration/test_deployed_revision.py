"""The deploy drift check (scripts/deployed_revision.py)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from scholar_lens.configs import Config
from scripts import deployed_revision as drift


class _Ssm:
    def __init__(self, value: str = "lens-dev-worker") -> None:
        self.value = value
        self.asked: list[str] = []

    def get_parameter(self, Name: str) -> dict[str, Any]:  # noqa: N803
        self.asked.append(Name)
        return {"Parameter": {"Value": self.value}}


class _Batch:
    """Active revisions 43 and 44 of the job definition (Batch lists a name's
    revisions in no promised order)."""

    def __init__(self, environment: list[dict[str, str]] | None) -> None:
        self.environment = environment
        self.asked: list[dict[str, Any]] = []

    def describe_job_definitions(self, **kw: Any) -> dict[str, Any]:
        self.asked.append(kw)
        if self.environment is None:
            return {"jobDefinitions": []}
        old = [{"name": "SCHOLAR_LENS_REVISION", "value": "older"}]
        return {
            "jobDefinitions": [
                {
                    "revision": 44,
                    "containerProperties": {"environment": self.environment},
                },
                {"revision": 43, "containerProperties": {"environment": old}},
            ]
        }


def test_the_revision_is_the_latest_active_job_definitions() -> None:
    ssm = _Ssm()
    batch = _Batch(
        [{"name": "X", "value": "1"}, {"name": "SCHOLAR_LENS_REVISION", "value": "abc"}]
    )
    assert drift.deployed_revision(ssm, batch, "lens", "dev") == "abc"
    assert ssm.asked == ["/lens/dev/batch-job-definition"]
    assert batch.asked == [{"jobDefinitionName": "lens-dev-worker", "status": "ACTIVE"}]
    assert drift.deployed_revision(ssm, _Batch([]), "lens", "dev") == ""
    assert drift.deployed_revision(ssm, _Batch(None), "lens", "dev") == ""


def test_an_arn_parameter_is_described_as_it_is() -> None:
    batch = _Batch([{"name": "SCHOLAR_LENS_REVISION", "value": "abc"}])
    arn = "arn:aws:batch:r:1:job-definition/w:44"
    assert drift.deployed_revision(_Ssm(arn), batch, "lens", "dev") == "abc"
    assert batch.asked == [{"jobDefinitions": [arn]}]


def test_the_source_head_is_the_last_image_source_commit() -> None:
    head = drift.source_head(Path(__file__).parents[2])
    assert len(head) == 12 and all(c in "0123456789abcdef" for c in head)


@pytest.mark.parametrize(
    ("deployed", "code"), [("abc123", 0), ("old456", 1), ("abc123+dirty", 1)]
)
def test_it_exits_1_when_the_image_is_behind(
    deployed: str, code: int, capsys: pytest.CaptureFixture[str]
) -> None:
    with (
        mock.patch.object(drift, "deploy_config", return_value=Config()),
        mock.patch.object(drift, "deploy_session"),
        mock.patch.object(drift, "deployed_revision", return_value=deployed),
        mock.patch.object(drift, "source_head", return_value="abc123"),
    ):
        assert drift.main() == code
    printed = json.loads(capsys.readouterr().out)
    assert printed == {"deployed": deployed, "source": "abc123", "current": code == 0}
