"""Tests for settling a checker's quoted finding after an edit."""

from __future__ import annotations

import pytest

from scholar_lens.domain.quoted import claim_fixed, finding_fixed, quoted_passages

DRAFT = (
    "하지만 보상 계산이 느리면 강화학습은 표본 효율이 떨어집니다. "
    '| 4 | 94.44 | 출력이 "Reasoning"과 "LLM Request"로 구조화됩니다 |'
)


@pytest.mark.parametrize(
    "finding,edited,fixed",
    [
        (  # the quoted sentence was rewritten
            '"하지만 보상 계산이 느리면 강화학습은 표본 효율이 떨어집니다." → '
            '원문은 "RL can be sample-inefficient"로 가능성만 말합니다.',
            "보상 계산이 느리면 강화학습은 표본 효율이 떨어질 수 있습니다.",
            True,
        ),
        (  # still there, wrapped differently
            '"하지만 보상 계산이 느리면 강화학습은 표본 효율이 떨어집니다." → 완화',
            "하지만 보상 계산이 느리면\n강화학습은 표본 효율이 떨어집니다.",
            False,
        ),
        (  # an escaped quote inside the span, and an ellipsis
            '"| 4 | 94.44 | 출력이 \\"Reasoning\\"과 ..." — 노드 2 지시문에 이미 있습니다',
            "| 4 | 94.44 | 구조가 바뀝니다 |",
            True,
        ),
        (  # quotes only the paper: nothing of the draft to look for
            '원문은 "RL can be sample-inefficient"로 가능성만 말합니다.',
            "",
            False,
        ),
        ("근거를 보강합니다.", "", False),  # quotes nothing
    ],
)
def test_finding_fixed(finding: str, edited: str, fixed: bool) -> None:
    assert finding_fixed(finding, DRAFT, edited) is fixed


def test_a_quote_of_the_paper_is_not_a_passage_of_the_draft() -> None:
    finding = '"하지만 보상 계산이" → 원문은 "RL can be sample-inefficient"입니다.'
    assert quoted_passages(finding, DRAFT) == [["하지만 보상 계산이"]]


def test_a_finding_quoting_two_passages_stays_open_while_one_remains() -> None:
    finding = '"보상 계산이 느리면" 및 "LLM Request" 둘 다 고칩니다'
    assert not finding_fixed(finding, DRAFT, "LLM Request 칸은 그대로")
    assert finding_fixed(finding, DRAFT, "둘 다 고쳤습니다")


@pytest.mark.parametrize(
    "problem,edited,fixed",
    [
        (
            "- LoRA는 모든 기준선을 이깁니다. || wrong: 일부만",
            "LoRA는 일부에서 앞섭니다.",
            True,
        ),
        (
            "- LoRA는 모든 기준선을 이깁니다. || wrong: 일부만",
            "LoRA는 모든 기준선을 이깁니다.",
            False,
        ),
        ("- 원문에 없는 문장입니다. || wrong: x", "", False),  # not from the old text
    ],
)
def test_claim_fixed(problem: str, edited: str, fixed: bool) -> None:
    assert claim_fixed(problem, "LoRA는 모든 기준선을 이깁니다.", edited) is fixed


def test_markup_added_around_a_passage_does_not_fix_it() -> None:
    finding = '"하지만 보상 계산이 느리면 강화학습은 표본 효율이 떨어집니다." → 완화'
    edited = "하지만 **보상 계산**이 느리면 [강화학습](https://x.org)은 표본 효율이 떨어집니다."
    assert not finding_fixed(finding, DRAFT, edited)


def test_italics_or_math_marks_added_around_a_passage_do_not_fix_it() -> None:
    finding = '"하지만 보상 계산이 느리면 강화학습은 표본 효율이 떨어집니다." → 완화'
    edited = "하지만 *보상 계산*이 느리면 강화학습은 표본 효율이 떨어집니다."
    assert not finding_fixed(finding, DRAFT, edited)


def test_a_fix_that_adds_a_wrong_claim_is_not_kept_even_with_fewer_problems() -> None:
    from scholar_lens.domain.quoted import fix_kept

    before = ["- A는 B입니다. || unsupported: x", "- C는 D입니다. || unsupported: y"]
    after = ["- E는 F입니다. || wrong: z"]
    assert not fix_kept(
        before, after, {"t": "A는 B입니다. C는 D입니다."}, {"t": "E는 F입니다."}
    )
    assert fix_kept(
        before, before[:1], {"t": "A는 B입니다. C는 D입니다."}, {"t": "A는 B입니다."}
    )


def test_a_kept_fix_still_notes_first_findings_left_in_the_text() -> None:
    from scholar_lens.domain.quoted import kept_problems

    before = [
        "- A는 B입니다. || wrong: x",
        "- C는 D입니다. || unsupported: y",
        "- E는 F입니다. || unsupported: z",
    ]
    after = ["- C는 D입니다. || unsupported: y again"]
    new = {"t": "A는 고쳤습니다. C는 D입니다. E는 F입니다."}
    kept = kept_problems(before, after, new)
    # A was fixed; C was found again (once); E was missed by the recheck.
    assert kept == [after[0], before[2]]


def test_a_bolded_wrong_label_counts() -> None:
    from scholar_lens.domain.quoted import fix_kept

    before = ["- A는 B입니다. || unsupported: x"]
    after = ["- C는 D입니다. || **wrong**: y"]
    assert not fix_kept(before, after, {"t": "A는 B입니다."}, {"t": "C는 D입니다."})


def test_a_finding_reported_again_with_other_punctuation_is_noted_once() -> None:
    from scholar_lens.domain.quoted import kept_problems

    before = ["- C는 D입니다. || unsupported: y"]
    after = ["- C는 D입니다 || unsupported: y"]  # no final period
    assert kept_problems(before, after, {"t": "C는 D입니다."}) == after


def test_a_fix_whose_recheck_misses_old_findings_is_not_kept_as_better() -> None:
    from scholar_lens.domain.quoted import fix_kept

    before = [f"- {s}는 그대로입니다. || unsupported: x" for s in ("A", "B", "C")]
    after = ["- G는 새로 썼습니다. || unsupported: y"]
    new = {
        "t": "A는 그대로입니다. B는 그대로입니다. C는 그대로입니다. G는 새로 썼습니다."
    }
    assert not fix_kept(before, after, {"t": new["t"]}, new)


def test_an_underscored_wrong_label_counts() -> None:
    from scholar_lens.domain.quoted import fix_kept

    before = ["- A는 B입니다. || unsupported: x"]
    after = ["- C는 D입니다. || _wrong_: y"]
    assert not fix_kept(before, after, {"t": "A는 B입니다."}, {"t": "C는 D입니다."})


def test_withdrawn_claim_lines_are_dropped() -> None:
    from scholar_lens.domain.quoted import reported_claims

    lines = [
        "A sentence. || wrong: the table says 70.2",
        "B sentence. || **Unsupported**: no source",
        "C sentence. || none",
        "D sentence. || fine: it matches Table 2",
        "E sentence without a verdict",
        # A || inside the copied sentence (a norm, code) does not decide.
        "노름 ||W||가 1을 넘습니다. || wrong: the bound is 2",
        "`a || b`를 씁니다. || unsupported: not in the paper",
        "F sentence. || none || wrong: the second reading stands",
        # A verdict word off the list is kept: only a withdrawal drops.
        "G sentence. || overstated: the paper says may",
        # Whole words only, and a report anywhere after the bar keeps it.
        "Code `a || none_flag` is set. || overstated: x",
        "X uses `p || fine_tune`.",
        "H sentence. || fine-grained claim is wrong",
        "I sentence. || none -- actually wrong: table 3",
        "J sentence. || OK, but unsupported: no source",
    ]
    assert reported_claims(lines) == [
        lines[0],
        lines[1],
        lines[4],
        lines[5],
        lines[6],
        lines[7],
        lines[8],
        *lines[9:],
    ]


def test_a_fix_whose_recheck_finds_more_problems_is_not_kept() -> None:
    # The disputed sentence is gone, but the recheck reports more (none of
    # them wrong): no better than the draft.
    from scholar_lens.domain.quoted import fix_kept

    before = ["- A는 B입니다. || unsupported: x"]
    after = [f"- {s}는 새 주장입니다. || unsupported: y" for s in ("C", "D", "E")]
    old = {"t": "A는 B입니다."}
    new = {"t": "C는 새 주장입니다. D는 새 주장입니다. E는 새 주장입니다."}
    assert not fix_kept(before, after, old, new)


def test_a_short_quote_never_settles_a_finding() -> None:
    from scholar_lens.domain.quoted import finding_fixed

    # "그" and "a" match anywhere by chance: they are no evidence of a fix.
    assert not finding_fixed('"그" is vague', "그 방법은 빠릅니다.", "새 문장입니다.")
    assert not finding_fixed('"a" is vague', "a method", "other text")


def test_a_word_starting_with_wrong_is_not_a_wrong_verdict() -> None:
    from scholar_lens.domain.quoted import fix_kept

    before = ["- A는 B입니다. || unsupported: x"]
    after = ["- C는 D입니다. || wrongly attributed? no: unsupported, y"]
    # Not a new "wrong": one problem for one, the old sentence gone, so kept.
    assert fix_kept(before, after, {"t": "A는 B입니다."}, {"t": "C는 D입니다."})


def test_a_disputed_sentence_is_found_with_its_markup() -> None:
    from scholar_lens.domain.quoted import locate_disputed

    text = (
        "## 결과\n\n첫 문장입니다. GEPA는 **두 모델** 모두에서 9.2배 짧았습니다. "
        "끝 문장입니다.\n\n다른 문단입니다."
    )
    problem = (
        "- GEPA는 두 모델 모두에서 9.2배 짧았습니다. || wrong: GPT-4.1 Mini는 7.5배"
    )
    found = locate_disputed(text, problem)
    assert found is not None
    sentence, paragraph = found
    assert sentence == "GEPA는 **두 모델** 모두에서 9.2배 짧았습니다."
    assert paragraph.startswith("첫 문장입니다.")
    assert locate_disputed(text, "- 어디에도 없는 문장입니다. || wrong: x") is None


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("- GEPA는 9.2배 짧았습니다.", "GEPA는 9.2배 짧았습니다."),
        ("1. GEPA는 9.2배 짧았습니다.", "GEPA는 9.2배 짧았습니다."),
        ("> GEPA는 9.2배 짧았습니다.", "GEPA는 9.2배 짧았습니다."),
        ("**결과.** GEPA는 9.2배 짧았습니다. 다음 문장.", "GEPA는 9.2배 짧았습니다."),
        ("- **EvoPrompt**: GEPA는 9.2배 짧았습니다.", "GEPA는 9.2배 짧았습니다."),
        (
            "- **APE**([Zhou](https://arxiv.org/abs/1)): GEPA는 9.2배 짧았습니다.",
            "GEPA는 9.2배 짧았습니다.",
        ),
        ("성능이 $x. y$ GEPA는 9.2배 짧았습니다.", None),
        ("| A | GEPA는 9.2배 짧았습니다. |", None),
        ("### GEPA는 9.2배 짧았습니다.", None),
        ("```\nGEPA는 9.2배 짧았습니다.\n```", None),
    ],
)
def test_the_locator_leaves_line_markup_out_or_skips_the_line(
    line: str, expected: str | None
) -> None:
    from scholar_lens.domain.quoted import locate_disputed

    found = locate_disputed(line, "- GEPA는 9.2배 짧았습니다. || wrong: 7.5배")
    assert (found[0] if found else None) == expected


@pytest.mark.parametrize(
    "line",
    [
        "API 비용은 $86였고 GEPA는 9.2배 짧았습니다.",
        "API 비용은 $86와 $120였고 GEPA는 9.2배 짧았습니다.",
    ],
)
def test_a_price_does_not_stop_the_locator(line: str) -> None:
    # A price's `$` is prose: an odd count, or two prices around the
    # sentence, is no split inline math.
    from scholar_lens.domain.quoted import locate_disputed

    problem = f"- {line} || wrong: 7.5배"
    assert locate_disputed(line, problem) == (line, line)
    second = f"앞 문장입니다. {line}"
    assert locate_disputed(second, problem) == (line, second)


def test_a_sentence_between_two_prices_is_located() -> None:
    from scholar_lens.domain.quoted import locate_disputed

    line = "비용은 $86입니다. GEPA는 9.2배 짧았습니다. 다른 비용은 $120입니다."
    found = locate_disputed(line, "- GEPA는 9.2배 짧았습니다. || wrong: 7.5배")
    assert found == ("GEPA는 9.2배 짧았습니다.", line)


def test_an_unlocated_split_sentence_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from scholar_lens.domain.quoted import locate_disputed

    with caplog.at_level("INFO", logger="scholar_lens.domain.quoted"):
        found = locate_disputed(
            "성능이 $x. y$ GEPA는 9.2배 짧았습니다.",
            "- GEPA는 9.2배 짧았습니다. || wrong: 7.5배",
        )
    assert found is None and "splits emphasis, code or math" in caplog.text


def test_wrong_is_told_from_unsupported() -> None:
    from scholar_lens.domain.quoted import is_wrong

    assert is_wrong("- A는 B입니다. || wrong: C")
    assert not is_wrong("- A는 B입니다. || unsupported: 근거 없음")
