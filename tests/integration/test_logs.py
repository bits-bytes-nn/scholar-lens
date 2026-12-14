"""The entrypoints' loggers: a log file outside AWS unless opted out."""

from __future__ import annotations

import logging

import pytest

from scholar_lens.entrypoints import logs


def _files(logger: logging.Logger) -> list[logging.Handler]:
    return [h for h in logger.handlers if isinstance(h, logging.FileHandler)]


@pytest.mark.parametrize(
    ("setting", "in_aws", "file"),
    [
        ("0", False, False),
        ("1", False, True),
        (None, False, True),
        (None, True, False),
    ],
)
def test_the_log_file_follows_the_setting_outside_aws(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,  # type: ignore[no-untyped-def]
    setting: str | None,
    in_aws: bool,
    file: bool,
) -> None:
    if setting is None:
        monkeypatch.delenv("SCHOLAR_LENS_LOG_FILE", raising=False)
    else:
        monkeypatch.setenv("SCHOLAR_LENS_LOG_FILE", setting)
    monkeypatch.setattr(logs, "is_running_in_aws", lambda: in_aws)
    monkeypatch.setattr(logs, "_log_file", lambda: tmp_path / "app.log")
    logger = logs.get_default_logger("scholar_lens.test_logs")
    try:
        assert bool(_files(logger)) is file
        assert len(logger.handlers) == 1 + file
    finally:
        for handler in logger.handlers:
            handler.close()
        logger.handlers.clear()


def test_the_test_session_writes_no_log_file() -> None:
    import scripts.deploy_infra  # noqa: F401  (builds the ``app`` logger)

    repo_logs = str(logs.Path(logs.__file__).resolve().parents[2] / "logs")
    for logger in (logging.getLogger("app"), logs.configure_logging()):
        assert not [
            h for h in _files(logger) if h.baseFilename.startswith(repo_logs)
        ], logger.name
