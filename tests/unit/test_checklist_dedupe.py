"""Each problem reaches the PR checklist once, and ordinary numbers are no
problem (docs/design.md, 4.5): measured on the published guides (blog PR
#160 DSPy, #161 SGLang, #162 LangGraph)."""

from __future__ import annotations

import pytest

from scholar_lens.domain.evidence import Evidence, EvidenceLedger
from scholar_lens.domain.evidence_draft import (
    RULE_PROBLEM,
    cited_numbers,
    noted_rules,
    section_problems,
)
from scholar_lens.domain.guide.evidence_guide import (
    identifier_notes,
    identifier_problems,
    strip_markers,
)
from scholar_lens.domain.markdown.lint import same_passage, writing_notes
from scholar_lens.domain.quoted_notes import quoted_note, settled_items
from scholar_lens.domain.text import clip
from scholar_lens.domain.verifiers import Problem, message_reports


def _evidence(eid: str, quote: str, kind: str = "number") -> Evidence:
    return Evidence(
        id=eid, paper_id="src-D1", kind=kind, claim=quote, quote=quote, anchor="S1"
    )


LEDGER = EvidenceLedger(
    items=[
        _evidence("E1", "the scheduler fences pages", kind="method"),
        _evidence("E3", "the benchmark sends 20 prompts at concurrency 20"),
        _evidence("E4", "a load test with 20 requests and max tokens 1024"),
        _evidence("E5", "SGLang reaches about 16,000 tokens per second"),
    ]
)


def _problems(
    markdown: str, earlier: dict[tuple[str, str], str] | None = None
) -> list[Problem]:
    return section_problems(
        markdown,
        title="t",
        own=["E1", "E3", "E4", "E5"],
        earlier=[],
        ledger=LEDGER,
        earlier_numbers=earlier or {},
        figure_urls=[],
        free_numbers="0 1 2 3",
    )


def _kinds(markdown: str, **kwargs: dict[tuple[str, str], str]) -> list[str]:
    return [p.kind for p in _problems(f"## t\n\n{markdown}\n", **kwargs)]


# ---- numbers that state no quantity ----------------------------------------------


@pytest.mark.parametrize(
    "sentence",
    [
        # #161: a page's date and the year of a benchmark.
        "Learn AI의 TensorRT-LLM 페이지(2026-12-12)는 2026년 H100에서 측정한 "
        "독립 벤치마크를 인용합니다.",
        "2026년 12월 3일에 나온 릴리스와 12월 패치가 있습니다.",
        "릴리스 노트는 2026/12/03에 올라왔습니다.",
        # #161/#162: versions after a package name, with a v, and pins.
        "이 글은 langgraph 1.3.4와 sglang v0.6.0을 기준으로 합니다.",
        "설치는 sglang==0.5 또는 패키지@1.2로 고정합니다.",
        # Inline code: a flag value or an argument, not a stated fact.
        "`--max-total-tokens 1024`와 `max_new_tokens=200`을 함께 넘깁니다.",
    ],
)
def test_dates_versions_and_inline_code_state_no_number(sentence: str) -> None:
    kinds = _kinds(sentence)
    assert "numbers_uncited" not in kinds, _problems(f"## t\n\n{sentence}\n")


@pytest.mark.parametrize(
    ("sentence", "number"),
    [
        ("처리량은 초당 16,000 토큰입니다.", "16,000"),
        # A count next to a date is still a count ("12개" is no month).
        ("2026년 릴리스는 12개 기능을 더했습니다.", "12"),
        # A two-part number is a quantity, not a version.
        ("지연은 평균 1.25초입니다.", "1.25"),
    ],
)
def test_a_quantity_still_needs_evidence(sentence: str, number: str) -> None:
    (p,) = [
        p for p in _problems(f"## t\n\n{sentence}\n") if p.kind == "numbers_uncited"
    ]
    assert f"[{number}]" in p.text


def test_a_number_repeats_only_from_the_same_evidence() -> None:
    """#161: "[20] already stated" for a running example's own parameters,
    stated in an earlier section from other evidence."""
    earlier = cited_numbers(
        "## 앞 절\n\n벤치마크는 프롬프트 20개를 동시성 20으로 보냅니다 [[E3]].\n",
        "0 1 2 3",
        LEDGER,
    )
    assert earlier == {("20", "E3")}
    by_section = {key: "앞 절" for key in earlier}
    other = "같은 서버에 요청 20개를 보내고 최대 1024 토큰을 받습니다 [[E4]]."
    assert "numbers_repeated" not in _kinds(other, earlier=by_section)
    again = "앞의 벤치마크는 프롬프트 20개를 보냅니다 [[E3]]."
    (p,) = [
        p
        for p in _problems(f"## t\n\n{again}\n", earlier=by_section)
        if p.kind == "numbers_repeated"
    ]
    assert p.item == "20" and "'앞 절'" in p.text


def test_numbers_no_cited_item_states_or_an_illustration_are_never_counted() -> None:
    md = (
        "## 앞 절\n\n스케줄러는 페이지 7개를 묶습니다 [[E1]]. "
        "예를 들어 요청 20개라면 넷으로 나뉩니다 [[EX]].\n"
    )
    assert cited_numbers(md, "0 1 2 3", LEDGER) == set()


# ---- writing-rule hits: a section's note, then the whole post -------------------

SECTION = (
    "## 메모리\n\n전송(PD 송수신), 비워진(vacated) 페이지와 fence된 바이트, 고정 "
    "페이지입니다 [[E1]]. forward는 스케줄러가 정합니다 [[E1]].\n"
)


def _noted(markdown: str) -> list[tuple[str, str]]:
    problems = [p for p in _problems(markdown) if p.kind == RULE_PROBLEM]
    reports = message_reports(problems)
    note = quoted_note(
        "Section 'x' still has: ",
        [(text, where) for text, where, _ in reports],
        markdown,
        problems=[p for _, _, p in reports],
    )
    return noted_rules(
        (kind, item, i.quote)
        for i in settled_items([note.render()], {note.render(): note}, markdown)
        for kind, item in i.problems
    )


def test_a_hit_a_section_note_reports_is_not_reported_again() -> None:
    """#161: four "English stem with a Korean ending" items repeated, word
    for word, hits that section notes already named."""
    noted = _noted(SECTION)
    assert [rule for rule, _ in noted] == [
        "English stem with a Korean ending 'fence된'"
    ]
    tldr = "## TL;DR\n\n다른 문장에서도 fence된 큐를 비웁니다.\n\n"
    post = strip_markers(tldr + SECTION)
    alone = writing_notes(post)
    assert len(alone) == 2
    # The TL;DR's hit of the same rule is another passage: it stays.
    (left,) = writing_notes(post, noted)
    assert "다른 문장에서도" in left


def test_passages_cut_with_and_without_markers_are_one_place() -> None:
    word = "fence된"
    section = "전송(PD 송수신), 비워진(vacated) 페이지와 fence된 바이트, 고정 페이지입니다 . forward는 스케줄"
    post = "전송(PD 송수신), 비워진(vacated) 페이지와 fence된 바이트, 고정 페이지입니다. forward는 스케줄러"
    assert same_passage(word, section, post) and same_passage(word, post, section)
    assert not same_passage(word, section, "다른 문장에서도 fence된 큐를 비웁니다.")
    assert not same_passage("", section, post)


# ---- the identifier check ------------------------------------------------------


def test_identifier_problems_are_labelled_and_reported_once() -> None:
    """#162: "Flags/metrics … never mention" listed three missing modules,
    which three section notes reported already."""
    module = "module `langgraph.checkpoint.memory` does not exist in langgraph 1.3.4"
    found = [
        *identifier_problems("unknown_flags", ["--disaggregation-transfer-backend"]),
        *identifier_problems("unknown_api", [module]),
        *identifier_problems("unknown_extras", ["sglang[turbo]"]),
    ]
    (api,) = [p for p in found if p.kind == "unknown_api"]
    assert api.text.startswith("modules, names or keyword arguments")
    notes = identifier_notes(found, {("unknown_api", module)})
    assert len(notes) == 2 and not any(module in n for n in notes)
    assert notes[0].startswith("Flags, arguments or metric names")
    assert notes[1].startswith("Install extras") and "sglang[turbo]" in notes[1]
    assert identifier_notes(found, {(p.kind, p.item) for p in found}) == []


def test_message_reports_list_each_grouped_problem() -> None:
    problems = [
        Problem("n", "numbers [1] here", "문장", item="1"),
        Problem("n", "numbers [2] here", "문장", item="2"),
        Problem("short", "too short"),
    ]
    assert message_reports(problems) == [
        ("numbers [1, 2] here", "문장", [("n", "1"), ("n", "2")]),
        ("too short", "", [("short", "")]),
    ]


def test_only_the_items_a_note_shows_count_as_reported() -> None:
    draft = " ".join(f"Figure {i} shows the result." for i in range(1, 9))
    note = quoted_note(
        "Section 'Results' still has: ",
        [(f"refers to Figure {i}", f"Figure {i} shows") for i in range(1, 9)],
        draft,
        problems=[[("figure", f"Figure {i}")] for i in range(1, 9)],
    )
    rendered = note.render()
    shown = settled_items([rendered], {rendered: note}, draft)
    assert [p for i in shown for p in i.problems] == [
        ("figure", f"Figure {i}") for i in range(1, 6)
    ]
    cut = settled_items([rendered], {rendered: note}, draft, max_chars=80)
    assert 0 < len(cut) < len(shown)
    assert all(i.text in clip(rendered, 80) for i in cut)


def test_an_item_cut_off_counts_even_when_its_text_shows_elsewhere() -> None:
    long = "uses a name: [client, client_v2] " + "x " * 200
    draft = "client client_v2 here"
    note = quoted_note(
        "Section 'Usage' still has: ",
        [(long, "client_v2"), ("uses a name: [client", "client here")],
        draft,
        problems=[[("name", "client_v2")], [("name", "client")]],
    )
    rendered = note.render()
    cut = settled_items([rendered], {rendered: note}, draft, max_chars=300)
    assert [p for i in cut for p in i.problems] == []
