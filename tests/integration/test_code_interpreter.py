"""The AgentCore code runner: the driver it runs, the stream it reads and
the session it always stops (no AWS call: a fake client)."""

from __future__ import annotations

import asyncio
import subprocess
import sys
from typing import Any

import pytest
from botocore.exceptions import ClientError, EventStreamError, SSOError

from scholar_lens.adapters.agentcore.code_interpreter import (
    SYSTEM_INTERPRETER,
    AgentCoreCodeRunner,
    install_code,
    read_stream,
    run_code,
)
from scholar_lens.application.ports import SandboxUnavailable
from scholar_lens.domain.program_run import program_script, read_outcomes


def _run(source: str, timeout: int = 60) -> str:
    return subprocess.run(
        [sys.executable, "-I", "-c", source],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    ).stdout


def test_the_driver_runs_the_program_and_prints_its_outcomes_only() -> None:
    script = program_script(["print('x' * 50)", "z"], block_timeout_s=5)
    out = _run(install_code([]) + run_code(script, 30))
    assert "xxxx" not in out
    assert [(r.index, r.ok) for r in read_outcomes(out)] == [(1, True), (2, False)]


def _result(stdout: str, *, error: bool = False, stderr: str = "") -> dict[str, Any]:
    return {
        "result": {
            "structuredContent": {"stdout": stdout, "stderr": stderr},
            "isError": error,
        }
    }


def _stream_error(code: str, message: str) -> Any:
    """What botocore does with an exception event of the stream: it raises
    ``EventStreamError`` while iterating, its code the event's member name
    (lower camel case, e.g. ``accessDeniedException``)."""

    def events() -> Any:
        raise EventStreamError(
            {"Error": {"Code": code, "Message": message}}, "InvokeCodeInterpreter"
        )
        yield  # pragma: no cover

    return events()


class _Client:
    def __init__(self, events: list[dict[str, Any]] | Exception) -> None:
        self.events = events
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def start_code_interpreter_session(self, **kw: Any) -> dict[str, Any]:
        self.calls.append(("start", kw))
        return {"sessionId": "s1"}

    def invoke_code_interpreter(self, **kw: Any) -> dict[str, Any]:
        self.calls.append(("invoke", kw))
        if isinstance(self.events, Exception):
            raise self.events
        return {
            "stream": (
                self.events if hasattr(self.events, "__next__") else iter(self.events)
            )
        }

    def stop_code_interpreter_session(self, **kw: Any) -> None:
        self.calls.append(("stop", kw))


class _Session:
    def __init__(self, client: _Client) -> None:
        self._client = client

    def client(self, name: str, **_: Any) -> _Client:
        assert name == "bedrock-agentcore"
        return self._client


def _runner(client: _Client, interpreter: str = "custom-1") -> AgentCoreCodeRunner:
    return AgentCoreCodeRunner(_Session(client), interpreter)  # type: ignore[arg-type]


def test_the_runner_returns_the_output_and_stops_the_session() -> None:
    client = _Client(
        [_result('out\n@@SCHOLAR_LENS_INSTALL_FAILED@@[["pkg==1"], "pkg==1: no"]')]
    )
    run = asyncio.run(_runner(client).run("p", requirements=["pkg==1"], timeout_s=30))
    assert "out" in run.stdout and run.failure == ""
    assert "pkg==1" in run.warning
    # The install and the program are separate invocations (each within the
    # 15-minute limit of a synchronous call).
    assert [c for c, _ in client.calls] == ["start", "invoke", "invoke", "stop"]
    assert len(client.calls[0][1]["clientToken"]) >= 33
    assert "pkg==1" in client.calls[1][1]["arguments"]["code"]


def test_the_system_interpreter_installs_nothing() -> None:
    client = _Client([_result("")])
    runner = _runner(client, SYSTEM_INTERPRETER)
    asyncio.run(runner.run("p", requirements=["pkg==1"], timeout_s=30))
    assert "pkg==1" not in client.calls[1][1]["arguments"]["code"]


@pytest.mark.parametrize(
    "events",
    [
        _stream_error("throttlingException", "slow down"),
        [_result("", error=True, stderr="kernel died")],
    ],
    ids=["exception-event", "driver-error"],
)
def test_a_sandbox_failure_is_unavailable_and_the_session_stops(
    events: Any,
) -> None:
    client = _Client(events)
    with pytest.raises(SandboxUnavailable):
        asyncio.run(_runner(client).run("p", requirements=[], timeout_s=30))
    assert client.calls[-1][0] == "stop"


def test_read_stream_joins_the_chunks() -> None:
    out, err, is_error = read_stream({"stream": [_result("a"), _result("b")]})
    assert (out, err, is_error) == ("ab", "", False)


def test_a_dropped_stream_is_unavailable() -> None:
    from urllib3.exceptions import ProtocolError

    def stream():  # type: ignore[no-untyped-def]
        yield _result("a")
        raise ProtocolError("connection broken")

    client = _Client([])
    client.events = stream()  # type: ignore[assignment]
    with pytest.raises(SandboxUnavailable):
        asyncio.run(_runner(client).run("p", requirements=[], timeout_s=30))
    assert client.calls[-1][0] == "stop"


def test_a_forged_install_line_from_the_program_is_ignored() -> None:
    forged = "@@SCHOLAR_LENS_INSTALL_FAILED@@{@@SCHOLAR_LENS_RESULT@@"
    client = _Client([_result(f"{forged}\n")])
    run = asyncio.run(_runner(client).run("p", requirements=[], timeout_s=30))
    assert run.warning == ""


def test_pins_off_their_versions_make_the_run_inexact() -> None:
    line = '@@SCHOLAR_LENS_VERSIONS@@{"pkg==1.0": "0.9", "ok==2": "2"}'
    client = _Client([_result(line + "\n")])
    run = asyncio.run(_runner(client).run("p", requirements=["pkg==1.0"], timeout_s=30))
    assert not run.exact and "pkg==1.0 (found 0.9)" in run.warning
    client = _Client([_result('@@SCHOLAR_LENS_VERSIONS@@{"ok==2": "2"}\n')])
    assert asyncio.run(
        _runner(client).run("p", requirements=["ok==2"], timeout_s=30)
    ).exact


def test_the_system_interpreter_is_inexact_and_says_so() -> None:
    client = _Client([_result("")])
    runner = _runner(client, SYSTEM_INTERPRETER)
    run = asyncio.run(runner.run("p", requirements=["pkg==1"], timeout_s=30))
    assert not run.exact and "not installed" in run.warning


@pytest.mark.parametrize(
    "error",
    [
        ClientError(
            {"Error": {"Code": "AccessDeniedException", "Message": "no"}},
            "InvokeCodeInterpreter",
        ),
        SSOError(),
    ],
    ids=["access-denied", "sso-expired"],
)
def test_refused_credentials_end_the_run_instead_of_skipping_the_examples(
    error: Exception,
) -> None:
    # The shared rule (retry.stops_the_run): no degraded "examples not run".
    client = _Client(error)
    with pytest.raises(type(error)):
        asyncio.run(_runner(client).run("p", requirements=[], timeout_s=30))
    assert client.calls[-1][0] == "stop"


def test_an_access_denied_stream_event_ends_the_run() -> None:
    """Refused access mid-stream is a refusal like any other: the run stops
    (``stops_the_run``) instead of noting the examples as not run."""
    from scholar_lens.adapters.retry import stops_the_run

    client = _Client(_stream_error("accessDeniedException", "not allowed"))
    with pytest.raises(ClientError) as raised:
        asyncio.run(_runner(client).run("p", requirements=[], timeout_s=30))
    assert stops_the_run(raised.value)
    assert client.calls[-1][0] == "stop"


def test_a_refused_session_start_ends_the_run() -> None:
    class _Refusing(_Client):
        def start_code_interpreter_session(self, **kw: Any) -> dict[str, Any]:
            raise ClientError(
                {"Error": {"Code": "AccessDeniedException", "Message": "no"}},
                "StartCodeInterpreterSession",
            )

    with pytest.raises(ClientError):
        asyncio.run(_runner(_Refusing([])).run("p", requirements=[], timeout_s=30))


def test_an_access_denied_event_stops_the_guide_review_not_a_note() -> None:
    """End to end through the engine: the whole-post review's sandbox run
    raises the refusal instead of noting the examples as not run."""
    from tests.unit.test_guide_engine import (
        _ledger,
        _outline,
        _run_engine,
        _typo_post,
        _TypoFix,
    )

    client = _Client(_stream_error("accessDeniedException", "not allowed"))
    engine = _run_engine(_TypoFix(), _runner(client))
    ledger = _ledger()
    written = _typo_post(engine, ledger)
    with pytest.raises(ClientError):
        asyncio.run(engine.review_post(_outline(), ledger, written))
    assert not [n for n in engine.notes if "were not run" in n]
