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


def test_the_environment_is_the_latest_active_job_definitions() -> None:
    ssm = _Ssm()
    batch = _Batch(
        [{"name": "X", "value": "1"}, {"name": "SCHOLAR_LENS_REVISION", "value": "abc"}]
    )
    env = drift.deployed_environment(ssm, batch, "lens", "dev")
    assert env == {"X": "1", "SCHOLAR_LENS_REVISION": "abc"}
    assert ssm.asked == ["/lens/dev/batch-job-definition"]
    assert batch.asked == [{"jobDefinitionName": "lens-dev-worker", "status": "ACTIVE"}]
    assert drift.deployed_environment(ssm, _Batch([]), "lens", "dev") == {}
    assert drift.deployed_environment(ssm, _Batch(None), "lens", "dev") == {}


def test_an_arn_parameter_is_described_as_it_is() -> None:
    batch = _Batch([{"name": "SCHOLAR_LENS_REVISION", "value": "abc"}])
    arn = "arn:aws:batch:r:1:job-definition/w:44"
    env = drift.deployed_environment(_Ssm(arn), batch, "lens", "dev")
    assert env["SCHOLAR_LENS_REVISION"] == "abc"
    assert batch.asked == [{"jobDefinitions": [arn]}]


def test_the_source_head_is_the_last_image_source_commit() -> None:
    head = drift.source_head(Path(__file__).parents[2])
    assert len(head) == 12 and all(c in "0123456789abcdef" for c in head)


@pytest.mark.parametrize(
    ("revision", "config", "code"),
    [
        ("abc123", "cfg1", 0),
        ("old456", "cfg1", 1),
        ("abc123+dirty", "cfg1", 1),
        ("abc123", "cfg0", 1),  # a config edit not deployed
        ("abc123", "", 1),  # a job definition from before the digest
    ],
)
def test_it_exits_1_when_the_image_or_config_is_behind(
    revision: str, config: str, code: int, capsys: pytest.CaptureFixture[str]
) -> None:
    environment = {"SCHOLAR_LENS_REVISION": revision, "SCHOLAR_LENS_CONFIG_SHA": config}
    with (
        mock.patch.object(drift, "deploy_config", return_value=Config()),
        mock.patch.object(drift, "deploy_session"),
        mock.patch.object(drift, "deployed_environment", return_value=environment),
        mock.patch.object(drift, "source_head", return_value="abc123"),
        mock.patch.object(drift, "config_digest", return_value="cfg1"),
    ):
        assert drift.main() == code
    printed = json.loads(capsys.readouterr().out)
    assert printed == {
        "deployed": revision,
        "source": "abc123",
        "deployed_config": config,
        "config": "cfg1",
        "current": code == 0,
    }


def test_the_config_digest_names_the_file_or_none(tmp_path: Path) -> None:
    from scripts.deploy_infra import config_digest

    path = tmp_path / "config.yaml"
    assert config_digest(path) == "none"
    path.write_text("a: 1\n")
    assert len(config_digest(path)) == 12
    before = config_digest(path)
    path.write_text("a: 2\n")
    assert config_digest(path) != before
