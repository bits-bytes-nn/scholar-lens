"""PR notes that quote the post settle against the final post
(domain/quoted_notes.py)."""

from __future__ import annotations

from scholar_lens.domain.quoted_notes import (
    COUNT,
    QuotedNote,
    normalized,
    quoted_note,
    settle_notes,
)
from scholar_lens.domain.verifiers import Problem, message_items, messages

DRAFT = (
    "## 운영\n\n첫 문장은 캐시를 씁니다 [[E1]]. 둘째 문장은 큐를 씁니다 [[E2]].\n\n"
    "셋째 문장은 [[E1], [E2]] 로그를 남깁니다.\n"
)
HEAD = f"Section '운영': check {COUNT} sentence(s) the evidence may not support: "


def _note() -> QuotedNote:
    return quoted_note(
        HEAD,
        [
            (
                "첫 문장은 캐시를 씁니다 [[E1]]. (unsupported)",
                "첫 문장은 캐시를 씁니다 [[E1]].",
            ),
            (
                "둘째 문장은 큐를 씁니다 [[E2]]. (unsupported)",
                "둘째 문장은 큐를 씁니다 [[E2]].",
            ),
            ("셋째 문장 (unsupported)", "셋째 문장은 [[E1], [E2]] 로그를 남깁니다."),
        ],
        DRAFT,
    )


def test_a_note_renders_as_the_old_format() -> None:
    assert _note().render() == (
        "Section '운영': check 3 sentence(s) the evidence may not support: "
        "첫 문장은 캐시를 씁니다 [[E1]]. (unsupported) | "
        "둘째 문장은 큐를 씁니다 [[E2]]. (unsupported) | 셋째 문장 (unsupported)"
    )


def test_normalized_drops_markers_keys_clip_marks_and_spaces() -> None:
    assert normalized("문장은 [[E1, E2]] 씁니다 [@key] .") == "문장은씁니다."
    assert normalized("[[E1], [E2]] 짧게…") == "짧게"


def test_items_whose_passage_the_final_post_lost_settle() -> None:
    """LangGraph (#162): 3 of 22 claim items were fixed by later stages and
    stayed on the checklist. Here a later fix rewrote the second sentence:
    its item goes and the count follows."""
    note = _note()
    final = DRAFT.replace("둘째 문장은 큐를 씁니다", "둘째 문장은 대기열을 씁니다")
    out = settle_notes([note.render()], {note.render(): note}, final)
    assert out == [
        "Section '운영': check 2 sentence(s) the evidence may not support: "
        "첫 문장은 캐시를 씁니다 [[E1]]. (unsupported) | 셋째 문장 (unsupported)"
    ]


def test_a_note_with_no_item_left_goes_and_other_notes_stay() -> None:
    note = _note()
    notes = ["The post has 900 characters of prose.", note.render()]
    out = settle_notes(notes, {note.render(): note}, "## 운영\n\n전부 새로 썼습니다.\n")
    assert out == ["The post has 900 characters of prose."]


def test_the_final_post_may_have_its_markers_stripped() -> None:
    note = _note()
    published = DRAFT.replace(" [[E1]]", "").replace(" [[E2]]", "")
    published = published.replace("[[E1], [E2]] ", "")
    assert settle_notes([note.render()], {note.render(): note}, published) == [
        note.render()
    ]


def test_a_passage_the_draft_did_not_have_never_settles() -> None:
    # A reviewer's paraphrase, or a message without a passage: kept.
    note = quoted_note(
        "Section '운영': review problems no fix addressed: ",
        [("flow: 고치세요 — in: 없는 문장", "없는 문장"), ("depth: 더 쓰세요", "")],
        DRAFT,
    )
    assert [i.quote for i in note.items] == ["", ""]
    assert settle_notes([note.render()], {note.render(): note}, "") == [note.render()]


def test_a_note_shows_at_most_its_shown_items_but_counts_all() -> None:
    note = quoted_note(
        f"{COUNT} items: ", [(f"i{k}", "") for k in range(7)], DRAFT, shown=5
    )
    assert note.render() == "7 items: i0 | i1 | i2 | i3 | i4"


def test_a_note_survives_a_checkpoint_round_trip() -> None:
    note = _note()
    again = QuotedNote.model_validate(note.model_dump(mode="json"))
    assert again == note and again.render() == note.render()


def test_message_items_keep_the_passage_of_grouped_problems() -> None:
    problems = [
        Problem("n", "numbers [1] here", "문장", item="1"),
        Problem("n", "numbers [2] here", "문장", item="2"),
        Problem("short", "too short"),
    ]
    assert message_items(problems) == [
        ("numbers [1, 2] here", "문장"),
        ("too short", ""),
    ]
    assert messages(problems) == [t for t, _ in message_items(problems)]
