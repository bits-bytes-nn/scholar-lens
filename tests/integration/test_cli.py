"""CLI exit codes and worker failure reporting (no real AWS)."""

from __future__ import annotations

import json
from typing import Any
from unittest import mock

import pytest
from botocore.exceptions import ClientError
from pydantic import BaseModel, ValidationError

from scholar_lens import cli
from scholar_lens.adapters.aws.batch import wait_for_job
from scholar_lens.adapters.aws.storage import BatchJobError
from scholar_lens.domain.jobs import (
    JobRequest,
    JobResult,
    JobStatusReport,
    SubmittedJob,
)


def _output(capsys: pytest.CaptureFixture) -> dict[str, Any]:
    return json.loads(capsys.readouterr().out)


class TestStatus:
    @pytest.mark.parametrize(
        "batch_status,result_status,code",
        [
            ("RUNNING", None, cli.EXIT_PENDING),
            ("FAILED", None, cli.EXIT_FAILED),
            ("SUCCEEDED", None, cli.EXIT_OK),  # no manifest (no bucket)
            ("SUCCEEDED", "succeeded", cli.EXIT_OK),
            ("FAILED", "rejected", cli.EXIT_REJECTED),
        ],
    )
    def test_exit_code(
        self,
        batch_status: str,
        result_status: str | None,
        code: int,
        capsys: pytest.CaptureFixture,
    ) -> None:
        report = JobStatusReport(job_id="j", batch_status=batch_status)
        if result_status:
            report.result = JobResult(kind="review", input="x", status=result_status)  # type: ignore[arg-type]
        with (
            mock.patch.object(cli, "_aws_context"),
            mock.patch(
                "scholar_lens.adapters.aws.batch.describe_job", return_value=report
            ),
        ):
            assert cli.main(["status", "j"]) == code
        assert _output(capsys)["batch_status"] == batch_status

    def test_a_failed_pr_has_its_own_exit_code(
        self, capsys: pytest.CaptureFixture
    ) -> None:
        report = JobStatusReport(job_id="j", batch_status="FAILED")
        report.result = JobResult(
            kind="review",
            input="x",
            status="failed",
            s3_uri="s3://b/post.md",
            pr_error="403 from GitHub",
        )
        with (
            mock.patch.object(cli, "_aws_context"),
            mock.patch(
                "scholar_lens.adapters.aws.batch.describe_job", return_value=report
            ),
        ):
            assert cli.main(["status", "j"]) == cli.EXIT_PR_FAILED
        assert _output(capsys)["result"]["pr_error"] == "403 from GitHub"

    def test_api_error_is_not_a_job_failure(
        self, capsys: pytest.CaptureFixture
    ) -> None:
        with (
            mock.patch.object(cli, "_aws_context"),
            mock.patch(
                "scholar_lens.adapters.aws.batch.describe_job",
                side_effect=BatchJobError("AccessDenied"),
            ),
        ):
            assert cli.main(["status", "j"]) == cli.EXIT_ERROR
        assert _output(capsys)["status"] == "error"

    def test_malformed_manifest_is_an_error_not_a_rejection(
        self, capsys: pytest.CaptureFixture
    ) -> None:
        context = mock.MagicMock()
        context.default_boto_session.client.return_value.describe_jobs.return_value = {
            "jobs": [{"status": "SUCCEEDED", "jobName": "n"}]
        }
        context.s3_handler.get_text.return_value = (
            '{"kind": "review", "status": "done", "input": "x"}'
        )
        context.config.resources.s3_prefix = "p"
        with mock.patch.object(cli, "_aws_context", return_value=context):
            assert cli.main(["status", "j"]) == cli.EXIT_ERROR
        assert _output(capsys)["status"] == "error"


def test_remote_submits_and_prints_the_job(capsys: pytest.CaptureFixture) -> None:
    submitted = SubmittedJob(job_id="j-1", job_name="n", kind="summarize", input="x")
    with (
        mock.patch.object(cli, "_aws_context"),
        mock.patch(
            "scholar_lens.adapters.aws.batch.submit_job", return_value=submitted
        ) as sub,
    ):
        assert cli.main(["summarize", "2106.09685", "--remote", "--no-pr"]) == 0
    request = sub.call_args.args[1]
    assert request == JobRequest(kind="summarize", source="2106.09685", create_pr=False)
    assert _output(capsys)["job_id"] == "j-1"


@pytest.mark.parametrize(
    ("plan", "submitted"),
    [
        ("s3://other-bucket/sl/p.json", False),
        ("s3://blog-bucket/elsewhere/p.json", False),
        ("s3://blog-bucket/sl/surveys/x/plan.json", True),
    ],
)
def test_remote_survey_write_checks_the_plan_bucket(
    plan: str, submitted: bool, capsys: pytest.CaptureFixture
) -> None:
    context = mock.MagicMock()
    context.s3_handler.bucket_name = "blog-bucket"
    context.config.resources.s3_prefix = "sl"
    job = SubmittedJob(job_id="j-1", job_name="n", kind="survey_write", input=plan)
    with (
        mock.patch.object(cli, "_aws_context", return_value=context),
        mock.patch(
            "scholar_lens.adapters.aws.batch.submit_job", return_value=job
        ) as sub,
    ):
        code = cli.main(["survey", "write", "--plan", plan, "--remote"])
    assert code == (cli.EXIT_OK if submitted else cli.EXIT_REJECTED)
    assert sub.called is submitted
    out = _output(capsys)
    if submitted:
        assert out["job_id"] == "j-1"
    else:
        assert out["status"] == "rejected" and "s3://blog-bucket/sl/" in out["error"]


@pytest.mark.parametrize(
    "argv", [["status", "j"], ["guide", "https://docs.example.com", "--remote"]]
)
def test_config_validation_error_is_an_error_not_a_rejection(
    argv: list[str], capsys: pytest.CaptureFixture
) -> None:
    class Strict(BaseModel):  # stands in for a config.yaml with a bad key
        n: int

    with pytest.raises(ValidationError) as config_error:
        Strict(n="x")  # type: ignore[arg-type]
    with mock.patch.object(cli, "_aws_context", side_effect=config_error.value):
        assert cli.main(argv) == cli.EXIT_ERROR
    assert _output(capsys)["status"] == "error"


def test_a_local_run_whose_pr_failed_exits_with_the_pr_code(
    capsys: pytest.CaptureFixture,
) -> None:
    result = JobResult(
        kind="summarize",
        input="2106.09685",
        status="failed",
        markdown_path="papers/post.md",
        s3_uri="s3://b/post.md",
        pr_error="403 from GitHub",
        error="Blog PR not created: 403 from GitHub",
    )
    with mock.patch("scholar_lens.entrypoints.runtime.run_job", return_value=result):
        assert cli.main(["summarize", "2106.09685"]) == cli.EXIT_PR_FAILED
    output = _output(capsys)
    assert output["status"] == "failed" and output["pr_error"] == "403 from GitHub"
    assert output["markdown_path"] == "papers/post.md"
    assert cli.EXIT_PR_FAILED not in (
        cli.EXIT_OK,
        cli.EXIT_FAILED,
        cli.EXIT_REJECTED,
        cli.EXIT_PENDING,
        cli.EXIT_ERROR,
        *cli.APP_REPORTED_EXIT_CODES,
    )


def test_the_help_lists_the_exit_codes(capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    assert f"{cli.EXIT_PR_FAILED} artifact saved" in capsys.readouterr().out


def test_invalid_request_is_rejected(capsys: pytest.CaptureFixture) -> None:
    with mock.patch.object(cli, "_aws_context") as context:
        assert cli.main(["summarize", " ", "--remote"]) == cli.EXIT_REJECTED
    context.assert_not_called()
    assert _output(capsys)["status"] == "rejected"


def test_an_invalid_request_reads_as_a_usage_error(
    capsys: pytest.CaptureFixture,
) -> None:
    assert cli.main(["survey", "plan", "x", "--since", "2025", "--until", "2020"]) == (
        cli.EXIT_REJECTED
    )
    error = _output(capsys)["error"]
    assert error.startswith(f"{cli.PROG}: invalid arguments: ")
    assert "errors.pydantic.dev" not in error and "input_value" not in error


def test_ctrl_c_in_a_local_run_prints_an_interrupted_result(
    capsys: pytest.CaptureFixture,
) -> None:
    from scholar_lens.entrypoints.runtime import INTERRUPTED_ERROR

    with mock.patch(
        "scholar_lens.entrypoints.runtime.run_job", side_effect=KeyboardInterrupt
    ):
        assert cli.main(["summarize", "2106.09685", "--no-pr"]) == cli.EXIT_FAILED
    output = _output(capsys)
    assert output["status"] == "failed"
    assert output["error"] == INTERRUPTED_ERROR
    assert output["kind"] == "summarize"


def test_ctrl_c_prints_the_recorded_cost_and_tokens(
    capsys: pytest.CaptureFixture,
) -> None:
    from scholar_lens.entrypoints.runtime import INTERRUPTED_ERROR

    recorded = JobResult(
        kind="summarize",
        input="2106.09685",
        error=INTERRUPTED_ERROR,
        input_tokens=1_200,
        estimated_cost_usd=0.42,
        duration_seconds=12.5,
    )
    interrupt = KeyboardInterrupt()
    interrupt.job_result = recorded  # type: ignore[attr-defined]
    with mock.patch("scholar_lens.entrypoints.runtime.run_job", side_effect=interrupt):
        assert cli.main(["summarize", "2106.09685", "--no-pr"]) == cli.EXIT_FAILED
    output = _output(capsys)
    assert output["error"] == INTERRUPTED_ERROR
    assert output["input_tokens"] == 1_200
    assert output["estimated_cost_usd"] == 0.42
    assert output["duration_seconds"] == 12.5


class TestWorker:
    @pytest.fixture(autouse=True)
    def _no_signal_handler(self) -> Any:
        with mock.patch.object(cli, "_raise_on_sigterm"):
            yield

    def test_bad_request_is_reported_with_its_kind(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
    ) -> None:
        monkeypatch.setenv("AWS_BATCH_JOB_ID", "job-7")
        with mock.patch(
            "scholar_lens.entrypoints.runtime.record_unstarted_run", return_value=True
        ) as record:
            code = cli.main(["worker", "--request", '{"kind": "guide"}'])
        assert code == cli.WORKER_REPORTED_REJECTED
        result = record.call_args.args[0]
        assert result.kind == "guide" and result.job_id == "job-7"
        assert _output(capsys)["status"] == "rejected"

    def test_sigterm_ends_the_process_without_joining_threads(self) -> None:
        def interrupted(*_args: Any, **_kwargs: Any) -> Any:
            raise SystemExit(143)  # what the SIGTERM handler raises

        request = '{"kind": "summarize", "source": "2106.09685"}'
        with (
            mock.patch(
                "scholar_lens.entrypoints.runtime.run_job", side_effect=interrupted
            ),
            mock.patch.object(cli.os, "_exit", side_effect=RuntimeError) as exit_,
            pytest.raises(RuntimeError),
        ):
            cli.main(["worker", "--request", request])
        exit_.assert_called_once_with(143)

    def test_sigterm_prints_the_recorded_result(
        self, capsys: pytest.CaptureFixture
    ) -> None:
        recorded = JobResult(kind="summarize", input="2106.09685", error="stopped")
        recorded.input_tokens = 900

        def interrupted(*_args: Any, **_kwargs: Any) -> Any:
            stop = SystemExit(143)
            stop.job_result = recorded  # type: ignore[attr-defined]
            raise stop

        request = '{"kind": "summarize", "source": "2106.09685"}'
        with (
            mock.patch(
                "scholar_lens.entrypoints.runtime.run_job", side_effect=interrupted
            ),
            mock.patch.object(cli.os, "_exit", side_effect=RuntimeError) as exit_,
            pytest.raises(RuntimeError),
        ):
            cli.main(["worker", "--request", request])
        exit_.assert_called_once_with(143)
        out = _output(capsys)
        assert out["error"] == "stopped" and out["input_tokens"] == 900

    def test_other_system_exits_propagate(self) -> None:
        def stopped(*_args: Any, **_kwargs: Any) -> Any:
            raise SystemExit(3)

        request = '{"kind": "summarize", "source": "2106.09685"}'
        with (
            mock.patch("scholar_lens.entrypoints.runtime.run_job", side_effect=stopped),
            mock.patch.object(cli.os, "_exit") as exit_,
            pytest.raises(SystemExit),
        ):
            cli.main(["worker", "--request", request])
        exit_.assert_not_called()

    def test_a_queued_request_for_the_evidence_paper_engine_is_rejected(
        self, capsys: pytest.CaptureFixture
    ) -> None:
        """A request queued before the engine was removed (docs/adr/0005)
        ends rejected with the reason, before any paid stage."""
        request = '{"kind": "review", "source": "2106.09685", "engine": "evidence"}'
        with (
            mock.patch(
                "scholar_lens.entrypoints.runtime.record_unstarted_run",
                return_value=True,
            ) as record,
            mock.patch("scholar_lens.entrypoints.runtime.run_job") as run,
        ):
            code = cli.main(["worker", "--request", request])
        assert code == cli.WORKER_REPORTED_REJECTED
        run.assert_not_called()
        result = record.call_args.args[0]
        assert result.kind == "review" and "no longer supported" in result.error
        assert _output(capsys)["status"] == "rejected"

    def test_unparseable_request_has_no_kind(
        self, capsys: pytest.CaptureFixture
    ) -> None:
        with mock.patch(
            "scholar_lens.entrypoints.runtime.record_unstarted_run", return_value=True
        ) as record:
            code = cli.main(["worker", "--request", "not json"])
        assert code == cli.WORKER_REPORTED_REJECTED
        assert record.call_args.args[0].kind is None
        capsys.readouterr()

    def test_a_rejected_worker_request_names_the_image_revision(
        self, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Version skew (an old image rejecting a new field) is when it matters.
        monkeypatch.setenv("SCHOLAR_LENS_REVISION", "abc123def456")
        with mock.patch(
            "scholar_lens.entrypoints.runtime.record_unstarted_run", return_value=True
        ) as record:
            cli.main(["worker", "--request", "not json"])
        assert record.call_args.args[0].revision == "abc123def456"
        capsys.readouterr()

    def test_crash_outside_run_job_is_reported(
        self, capsys: pytest.CaptureFixture
    ) -> None:
        request = JobRequest(kind="summarize", source="x")
        with (
            mock.patch(
                "scholar_lens.entrypoints.runtime.run_job",
                side_effect=ImportError("faiss"),
            ),
            mock.patch(
                "scholar_lens.entrypoints.runtime.record_unstarted_run",
                return_value=True,
            ) as record,
        ):
            code = cli.main(["worker", "--request", request.model_dump_json()])
        assert code == cli.WORKER_REPORTED_FAILED
        assert "ImportError: faiss" in (record.call_args.args[0].error or "")
        assert _output(capsys)["status"] == "failed"

    def test_failed_run_whose_notification_failed_exits_4(
        self, capsys: pytest.CaptureFixture
    ) -> None:
        request = JobRequest(kind="summarize", source="x")
        result = JobResult(kind="summarize", input="x", error="boom")
        result.notification_failed = True
        with mock.patch(
            "scholar_lens.entrypoints.runtime.run_job", return_value=result
        ):
            code = cli.main(["worker", "--request", request.model_dump_json()])
        assert code == cli.EXIT_ERROR and code not in cli.APP_REPORTED_EXIT_CODES
        assert "notification_failed" not in _output(capsys)

    def test_reported_failure_and_success_exit_codes(
        self, capsys: pytest.CaptureFixture
    ) -> None:
        request = JobRequest(kind="summarize", source="x")
        for status, pr_error, expected in (
            ("failed", None, cli.WORKER_REPORTED_FAILED),
            # The failure notification went out: an app-reported failure.
            ("failed", "403 from GitHub", cli.WORKER_REPORTED_FAILED),
            ("succeeded", None, cli.EXIT_OK),
        ):
            result = JobResult(
                kind="summarize", input="x", status=status, pr_error=pr_error
            )
            with mock.patch(
                "scholar_lens.entrypoints.runtime.run_job", return_value=result
            ):
                assert (
                    cli.main(["worker", "--request", request.model_dump_json()])
                    == expected
                )
        capsys.readouterr()

    def test_unsent_report_exits_outside_the_app_reported_codes(
        self, capsys: pytest.CaptureFixture
    ) -> None:
        # The stack's EventBridge rule then notifies instead.
        with mock.patch(
            "scholar_lens.entrypoints.runtime.record_unstarted_run",
            side_effect=ImportError("broken image"),
        ):
            code = cli.main(["worker", "--request", "{}"])
        assert code == cli.EXIT_ERROR
        assert code not in cli.APP_REPORTED_EXIT_CODES
        capsys.readouterr()


class TestWaitForJobTransientErrors:
    @staticmethod
    def _error(code: str, status: int) -> BatchJobError:
        try:
            raise ClientError(
                {
                    "Error": {"Code": code},
                    "ResponseMetadata": {"HTTPStatusCode": status},
                },
                "DescribeJobs",
            )
        except ClientError as e:
            try:
                raise BatchJobError("describe failed") from e
            except BatchJobError as wrapped:
                return wrapped

    def test_throttled_poll_is_skipped(self) -> None:
        replies: list[Any] = [
            JobStatusReport(job_id="j", batch_status="RUNNING"),
            self._error("ThrottlingException", 400),
            JobStatusReport(job_id="j", batch_status="SUCCEEDED"),
        ]

        def describe() -> JobStatusReport:
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply

        report = wait_for_job(
            describe, timeout_seconds=100, sleep=lambda _s: None, clock=lambda: 0.0
        )
        assert report.batch_status == "SUCCEEDED"

    def test_network_error_while_polling_is_skipped(self) -> None:
        from botocore.exceptions import EndpointConnectionError

        def wrapped() -> BatchJobError:
            try:
                raise EndpointConnectionError(endpoint_url="https://batch")
            except EndpointConnectionError as e:
                try:
                    raise BatchJobError("describe failed") from e
                except BatchJobError as error:
                    return error

        replies: list[Any] = [
            JobStatusReport(job_id="j", batch_status="RUNNING"),
            wrapped(),
            JobStatusReport(job_id="j", batch_status="FAILED"),
        ]

        def describe() -> JobStatusReport:
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply

        report = wait_for_job(
            describe, timeout_seconds=100, sleep=lambda _s: None, clock=lambda: 0.0
        )
        assert report.batch_status == "FAILED"

    def test_first_poll_is_protected_too(self) -> None:
        replies: list[Any] = [
            self._error("ThrottlingException", 400),
            JobStatusReport(job_id="j", batch_status="SUCCEEDED"),
        ]

        def describe() -> JobStatusReport:
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply

        report = wait_for_job(
            describe, timeout_seconds=100, sleep=lambda _s: None, clock=lambda: 0.0
        )
        assert report.batch_status == "SUCCEEDED"

    def test_access_denied_propagates(self) -> None:
        error = self._error("AccessDeniedException", 403)
        calls = iter([JobStatusReport(job_id="j", batch_status="RUNNING")])

        def describe() -> JobStatusReport:
            report = next(calls, None)
            if report is None:
                raise error
            return report

        with pytest.raises(BatchJobError):
            wait_for_job(
                describe, timeout_seconds=100, sleep=lambda _s: None, clock=lambda: 0.0
            )


@pytest.mark.parametrize("value", ["nan", "inf", "-1", "soon"])
def test_status_timeout_must_be_finite_and_non_negative(value: str) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.build_parser().parse_args(["status", "job-1", "--wait", "--timeout", value])
    assert exit_info.value.code == 2


def test_status_timeout_accepts_seconds() -> None:
    args = cli.build_parser().parse_args(["status", "job-1", "--timeout", "90"])
    assert args.timeout == 90.0


@pytest.mark.parametrize("argv", [["review"], ["summarize", "2106.09685", "--typo"]])
def test_usage_errors_print_one_json_object(
    capsys: pytest.CaptureFixture, argv: list[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)
    assert exit_info.value.code == cli.EXIT_REJECTED
    out = _output(capsys)
    assert out["status"] == "rejected" and "scholar-lens" in out["error"]


def test_costs_with_until_before_since_is_rejected_without_credentials(
    capsys: pytest.CaptureFixture,
) -> None:
    with mock.patch.object(cli, "_aws_context") as context:
        code = cli.main(["costs", "--since", "2026-11-05", "--until", "2026-11-01"])
    assert code == cli.EXIT_REJECTED and not context.called
    assert "--until" in _output(capsys)["error"]


def test_cancel_reports_the_job_and_errors_as_json(
    capsys: pytest.CaptureFixture,
) -> None:
    from scholar_lens.domain.jobs import CancelledJob

    queue = mock.MagicMock()
    queue.cancel.return_value = CancelledJob(
        job_id="j", previous_status="RUNNING", reason="r"
    )
    with (
        mock.patch.object(cli, "_aws_context"),
        mock.patch("scholar_lens.bootstrap.job_queue", return_value=queue),
    ):
        assert cli.main(["cancel", "j"]) == cli.EXIT_OK
    assert _output(capsys)["previous_status"] == "RUNNING"
    from scholar_lens.domain.jobs import JobAlreadyFinished

    queue.cancel.side_effect = JobAlreadyFinished("already SUCCEEDED")
    with (
        mock.patch.object(cli, "_aws_context"),
        mock.patch("scholar_lens.bootstrap.job_queue", return_value=queue),
    ):
        assert cli.main(["cancel", "j"]) == cli.EXIT_REJECTED
    assert _output(capsys)["status"] == "rejected"
    from scholar_lens.domain.jobs import JobAlreadyFinished

    queue.cancel.side_effect = JobAlreadyFinished("already SUCCEEDED")
    with (
        mock.patch.object(cli, "_aws_context"),
        mock.patch("scholar_lens.bootstrap.job_queue", return_value=queue),
    ):
        assert cli.main(["cancel", "j"]) == cli.EXIT_REJECTED
    assert _output(capsys)["status"] == "rejected"
    queue.cancel.side_effect = RuntimeError("denied")
    with (
        mock.patch.object(cli, "_aws_context"),
        mock.patch("scholar_lens.bootstrap.job_queue", return_value=queue),
    ):
        assert cli.main(["cancel", "j"]) == cli.EXIT_ERROR
    assert _output(capsys)["status"] == "error"


def test_the_cost_ceiling_flag_reaches_the_request() -> None:
    args = cli.parse_args(["review", "2106.09685", "--max-cost-usd", "7.5"])
    assert cli._request_from_args(args).max_cost_usd == 7.5
    # Sent to Batch only when set: an older worker sees no new field otherwise.
    plain = cli._request_from_args(cli.parse_args(["review", "2106.09685"]))
    assert "max_cost_usd" not in plain.model_dump(exclude_defaults=True)
    assert "engine" not in plain.model_dump()


@pytest.mark.parametrize("engine", ["sections", "evidence"])
def test_the_engine_flag_is_gone(
    engine: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """The sections engine writes every review and summary (ADR 0005)."""
    with pytest.raises(SystemExit):
        cli.parse_args(["review", "2106.09685", "--engine", engine])
    assert "unrecognized arguments: --engine" in capsys.readouterr().out
