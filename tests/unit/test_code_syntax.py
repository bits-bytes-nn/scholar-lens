"""Every Python block of a guide section parses, in any section: the
section's verifier set reports one that does not (domain/program.py
``syntax_problems``, run by ``guide_draft_problems``)."""

from __future__ import annotations

import pytest

from scholar_lens.domain.guide.evidence_guide import guide_draft_problems
from scholar_lens.domain.program import (
    EXCERPT_MARKER,
    SYNTAX_PROBLEM,
    syntax_problems,
)
from scholar_lens.domain.verifiers import VerifierSet


def _section(code: str, info: str = "python") -> str:
    return f"## 내부 구조\n\n코드는 이렇습니다 [[E1]].\n\n```{info}\n{code}```\n"


# Faults found in local guide outputs (9 of 896 blocks): a signature with
# no body, a fragment indented as a method, a call left open.
BROKEN = [
    "async def event_loop_cycle(\n    agent: Agent,\n) -> AsyncGenerator[TypedEvent, None]\n",
    "# Summarizer 클래스 안에 추가한다\n    async def _stream(self, text: str):\n        pass\n",
    "app = serve.run(\n    Router.bind(),\n    ),\n)\n",
    "class Router:\n    async def choose_replicas(self, ...):\n        pass\n",
]


@pytest.mark.parametrize("code", BROKEN)
def test_a_block_that_does_not_parse_is_a_problem(code: str) -> None:
    (problem,) = syntax_problems(_section(code))
    assert problem.kind == SYNTAX_PROBLEM
    assert "does not parse" in problem.text and EXCERPT_MARKER in problem.text
    assert problem.where == code.strip().split("\n")[0][:120]
    assert problem in guide_draft_problems(_section(code))


@pytest.mark.parametrize(
    "code,info",
    [
        ("def handler(request):\n    ...\n", "python"),
        (f"{EXCERPT_MARKER}\nasync def event_loop_cycle(\n) -> None\n", "python"),
        (">>> x = 1\n>>> x +\n", "python"),
        ("%pip install ray\nimport ray\n", "python"),
        ("pip install 'ray[serve]'\n", "bash"),
        ("def f(:\n", "text"),
    ],
    ids=["placeholder", "excerpt", "repl", "notebook", "shell", "not-python"],
)
def test_blocks_a_reader_does_not_paste_as_python_are_left_out(
    code: str, info: str
) -> None:
    assert syntax_problems(_section(code, info)) == []


def test_a_fix_that_leaves_the_same_fault_in_a_rewritten_block_adds_none() -> None:
    checks = VerifierSet((syntax_problems,))
    before = _section(BROKEN[0])
    after = _section(BROKEN[0].replace("agent: Agent", "agent: Agent, limit: int"))
    assert checks.added(before, after) == []
    assert checks.added(before, before + _section(BROKEN[2]))


def test_blocks_pair_their_fences_as_commonmark_does() -> None:
    from scholar_lens.domain.program import python_blocks

    # A list item's block closed at column 0 ends there; the next is its own.
    listed = (
        "1. 설치합니다.\n\n   ```python\n   x = 1\n```\n\n본문입니다.\n\n"
        "```python\ny = 2\n```\n"
    )
    assert python_blocks(listed) == ["x = 1", "y = 2"]
    assert syntax_problems(listed) == []
    # A longer closer closes the block, which is then checked.
    longer = "```python\ndef f(:\n````\n"
    assert python_blocks(longer) == ["def f(:"]
    assert [p.kind for p in syntax_problems(longer)] == [SYNTAX_PROBLEM]
    # A block in a quote is read without its quote marks.
    quoted = "> ```python\n> def f(:\n> ```\n"
    assert python_blocks(quoted) == ["def f(:"]
    assert [p.kind for p in syntax_problems(quoted)] == [SYNTAX_PROBLEM]
