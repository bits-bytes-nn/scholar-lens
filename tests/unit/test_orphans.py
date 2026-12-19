"""What deleting unsupported sentences orphans (domain/orphans.py). The
regression cases are rebuilt from three published guides (blog PRs #160
DSPy, #161 SGLang, #162 LangGraph): the kept text and the removed sentences
are the posts' and their PR notes'; the evidence markers are restored as
the writer gives them (a cited fact, an uncited set-up or ``[[EX]]``)."""

from __future__ import annotations

import pytest

from scholar_lens.domain.evidence_draft import drop_sentences
from scholar_lens.domain.orphans import Orphan, deletion_orphans, present

# DSPy (#160): an illustration set up, its working-through removed.
DSPY_REMOVED = [
    "그러면 통과한 실행마다 ReAct 작성기 쪽 `Predict`의 입출력과 심판 쪽 `Predict`의 "
    "입출력이 함께 데모 후보가 됩니다 [[E160]].",
    "통과 여부는 최종 하이쿠 하나로만 판정했지만, 결과적으로 중간 모듈마다 시연 예제가 "
    "생깁니다 [[E162]].",
]
DSPY_SETUP = (
    "훈련 입력 여러 개로 교사를 돌렸더니 그중 일부가 메트릭을 통과했다고 합시다 [[EX]]."
)
DSPY = (
    "## 메트릭으로 프로그램을 컴파일하는 옵티마이저\n\n"
    f"흐름을 구체적으로 따라가 보겠습니다. 다음은 가상의 예입니다. {DSPY_SETUP} "
    + " ".join(DSPY_REMOVED)
    + "\n\n> **핵심:** 메트릭은 최종 출력만 채점합니다 [[E160]].\n"
)

# SGLang (#161): the premise of a worked TPOT example removed, its
# conclusion ("100과 33.3의 평균") kept.
SGLANG_REMOVED = (
    "가상의 수치로 차이를 보면, TPOT가 10 ms와 30 ms인 요청 두 개의 평균 TPOT는 20 ms이고 "
    "역수는 50 tokens/s입니다."
)
SGLANG_KEPT = "실제 평균 TPS는 100과 33.3의 평균인 약 66.7 tokens/s입니다 [[EX]]."
SGLANG = (
    "## Prometheus 메트릭\n\n### 요청 단위로 세는 TTFT와 TPOT\n\n"
    "요청 하나의 디코드 속도(tokens/s)는 TPOT의 역수입니다 [[E112]]. 반면 평균 TPOT의 "
    f"역수는 평균 TPS가 아닙니다 [[E112]]. {SGLANG_REMOVED} {SGLANG_KEPT} 대시보드에 "
    "처리량을 표시할 때는 분위수끼리 뒤집어서 변환합니다 [[E113]].\n"
)

# LangGraph (#162): the sentence the subsection's heading names removed.
LANGGRAPH_REMOVED = (
    "런타임은 반복마다 채널 버전을 비교해 실행할 노드를 고릅니다 [[E124]]."
)
LANGGRAPH_HEADING = "채널 버전을 비교해 다음 노드를 고르는 슈퍼스텝 루프"
LANGGRAPH = (
    "## Pregel 슈퍼스텝 실행과 스레드별 체크포인트\n\n"
    "LangGraph 그래프는 이산적인 슈퍼스텝 단위로 실행됩니다 [[E120]].\n\n"
    f"### {LANGGRAPH_HEADING}\n\n"
    "병렬로 실행되는 노드들은 한 슈퍼스텝을 공유하고, 순차로 실행되는 노드들은 각자 다른 "
    f"슈퍼스텝을 씁니다 [[E120]]. {LANGGRAPH_REMOVED} 노드는 들어오는 엣지로 입력을 받으면 "
    "활성화됩니다 [[E120]].\n\n"
    "노드 실행이 끝나면 그 스텝에서 노드들이 쓴 값으로 채널을 갱신합니다 [[E121]]. "
    "BSP/Pregel 모델을 택한 이유는 동시성이 결정론적이고 루프(순환)를 온전히 지원하기 "
    "때문입니다 [[E122]].\n"
)

LEAD_IN = "설정은 다음과 같습니다:"
ITEMS = ["`a`는 켜짐입니다 [[E1]].", "`b`는 꺼짐입니다 [[E2]]."]
LISTED = (
    f"## 설정\n\n{LEAD_IN}\n\n- {ITEMS[0]}\n- {ITEMS[1]}\n\n"
    "## 다음 절\n\n다른 문장입니다 [[E3]].\n"
)


@pytest.mark.parametrize(
    "before,removed,kind,text",
    [
        (DSPY, DSPY_REMOVED, "setup", DSPY_SETUP),
        (SGLANG, [SGLANG_REMOVED], "continues", SGLANG_KEPT),
        (LANGGRAPH, [LANGGRAPH_REMOVED], "heading", LANGGRAPH_HEADING),
        (LISTED, ITEMS, "lead_in", LEAD_IN),
    ],
    ids=["dspy-setup", "sglang-continues", "langgraph-heading", "lead-in"],
)
def test_a_deletion_names_what_it_orphaned(
    before: str, removed: list[str], kind: str, text: str
) -> None:
    found = deletion_orphans(before, removed)
    assert [(o.kind, o.text) for o in found] == [(kind, text)]
    assert found[0].removed in removed
    # The kept passage is still in the text the deletion leaves.
    assert present(text, drop_sentences(before, removed))


def test_nothing_removed_orphans_nothing() -> None:
    assert deletion_orphans(SGLANG, []) == []


def test_a_cited_sentence_after_a_removed_one_stands_on_its_evidence() -> None:
    # The sentence after the removed one cites evidence: it is not stranded.
    before = "## A\n\n첫 문장입니다 [[E1]]. 둘째 문장입니다 [[E2]]. 셋째 문장입니다 [[E3]].\n"
    assert deletion_orphans(before, ["둘째 문장입니다 [[E2]]."]) == []


def test_an_uncited_sentence_after_a_removed_one_in_another_paragraph_is_not_flagged() -> (
    None
):
    before = "## A\n\n첫 문장입니다 [[E1]].\n\n그래서 이렇게 씁니다.\n"
    assert deletion_orphans(before, ["첫 문장입니다 [[E1]]."]) == []


def test_an_unmarked_set_up_before_a_removed_tail_is_not_flagged() -> None:
    # Only a marked illustration counts as a set-up (an uncited sentence
    # before a removed tail was a false positive in 2 of 3 on local guides).
    before = (
        "## A\n\n배포 바깥은 사정이 다릅니다. 동기로 결과를 받아도 됩니다 [[E15]].\n"
    )
    assert deletion_orphans(before, ["동기로 결과를 받아도 됩니다 [[E15]]."]) == []


def test_a_lead_in_whose_block_partly_remains_is_not_orphaned() -> None:
    assert deletion_orphans(LISTED, ITEMS[:1]) == []


def test_a_lead_in_before_a_removed_paragraph_is_orphaned() -> None:
    before = "## A\n\n두 경로는 아래와 같습니다.\n\n첫째는 HTTP입니다 [[E1]].\n\n## B\n\n끝입니다 [[E2]].\n"
    found = deletion_orphans(before, ["첫째는 HTTP입니다 [[E1]]."])
    assert [(o.kind, o.text) for o in found] == [
        ("lead_in", "두 경로는 아래와 같습니다.")
    ]


def test_a_heading_whose_words_the_kept_text_still_has_is_not_orphaned() -> None:
    before = (
        "## A\n\n### 채널 버전 비교\n\n채널 버전을 비교합니다 [[E1]]. "
        "버전이 다르면 비교 뒤에 실행합니다 [[E2]].\n"
    )
    assert deletion_orphans(before, ["채널 버전을 비교합니다 [[E1]]."]) == []


def test_a_section_heading_is_not_judged() -> None:
    # The section's own (##) heading is the outline's; only subsections are.
    before = "## 채널 버전을 비교하는 루프\n\n런타임은 채널 버전을 비교합니다 [[E1]]. 다른 사실입니다 [[E2]].\n"
    assert deletion_orphans(before, ["런타임은 채널 버전을 비교합니다 [[E1]]."]) == []


def test_a_removed_table_row_counts_as_its_block() -> None:
    before = (
        "## A\n\n플래그는 다음과 같습니다:\n\n| 플래그 | 뜻 |\n| --- | --- |\n"
        "| `--x` | 켬 [[E1]] |\n"
    )
    # The header and rule rows stay, so the block is not removed whole.
    assert deletion_orphans(before, ["| `--x` | 켬 [[E1]] |"]) == []


def test_the_message_names_the_removed_text_and_the_kept_passage() -> None:
    orphan = Orphan("continues", SGLANG_KEPT, SGLANG_REMOVED)
    assert "removed" in orphan.message and "33.3" in orphan.message
    assert "TPOT가 10 ms" in orphan.message
    assert "retitle" in Orphan("heading", "제목", "문장").message


def test_present_reads_past_markers_and_spacing() -> None:
    assert present("역수입니다 [[E1]].", "TPOT의 역수입니다 .")
    assert not present("없는 문장입니다.", "TPOT의 역수입니다.")


def test_a_list_right_under_its_lead_in_removed_whole_orphans_it() -> None:
    before = LISTED.replace(f"{LEAD_IN}\n\n", f"{LEAD_IN}\n")
    found = deletion_orphans(before, ITEMS)
    assert [(o.kind, o.text) for o in found] == [("lead_in", LEAD_IN)]


def test_only_the_subsection_that_lost_sentences_is_judged() -> None:
    before = (
        "## A\n\n### 버전 비교 루프\n\n버전을 비교합니다 [[E1]].\n\n"
        "### 채널 갱신 단계\n\n채널 갱신은 단계 끝에 합니다 [[E2]]. 다른 사실입니다 [[E3]].\n"
    )
    found = deletion_orphans(before, ["채널 갱신은 단계 끝에 합니다 [[E2]]."])
    assert [(o.kind, o.text) for o in found] == [("heading", "채널 갱신 단계")]
