"""The PR body's blocking list and review checklist (domain/publishing.py)."""

from __future__ import annotations

import pytest

from scholar_lens.domain.publishing import (
    CHECKLIST_ITEM_MAX_CHARS,
    PR_BODY_BEGIN,
    PR_BODY_END,
    PR_BODY_MAX_CHARS,
    PREVIOUS_DESCRIPTION,
    KeptPrText,
    s3_images_folder,
    s3_post_folder,
    s3_rejected_folder,
    with_review_checklist,
)


def test_each_item_is_listed_once() -> None:
    body = with_review_checklist("b", ["w1", "w2", "w1"], blocking=["x", "x"])
    assert body.count("- [ ] w1") == 1 and body.count("- [ ] x") == 1
    assert body.index("w1") < body.index("w2")


def test_a_long_checklist_is_cut_under_githubs_limit() -> None:
    warnings = [f"note {i}: " + "y" * 1_000 for i in range(200)]
    body = with_review_checklist("b", warnings, blocking=["keep me"])
    assert len(body) <= PR_BODY_MAX_CHARS
    assert "- [ ] keep me" in body and "- [ ] note 0:" in body
    shown = body.count("- [ ] note ")
    assert 0 < shown < 200
    assert f"{200 - shown} more item(s) not shown" in body


def test_a_short_checklist_is_whole() -> None:
    body = with_review_checklist("b", ["a", "b"])
    assert "not shown" not in body
    assert body.endswith("### Review checklist\n- [ ] a\n- [ ] b")


def test_a_long_item_is_cut_not_hidden() -> None:
    """The published guides had items of up to 2,123 characters: each shows
    its start, marked as cut (the run's result keeps it whole)."""
    long = "Section 'A' still has: " + "numbers [1] here; " * 200
    body = with_review_checklist(
        "b", ["first", long, "last"], blocking=["x " * PR_BODY_MAX_CHARS]
    )
    items = [line for line in body.split("\n") if line.startswith("- [ ] ")]
    assert len(items) == 4 and "not shown" not in body
    assert all(len(i) <= len("- [ ] ") + CHECKLIST_ITEM_MAX_CHARS for i in items)
    assert "- [ ] first" in body and "- [ ] last" in body
    assert any(i.startswith("- [ ] Section 'A' still has: ") for i in items)
    assert all(i.endswith("…") for i in items if "numbers" in i or "x x" in i)


def test_items_the_same_once_cut_are_listed_once() -> None:
    head = "y" * CHECKLIST_ITEM_MAX_CHARS
    body = with_review_checklist("b", [head + " one", head + " two"])
    assert body.count("- [ ] ") == 1


def test_the_publishers_notes_lead_and_survive_a_cut(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from scholar_lens.domain.publishing import PublishRequest

    request = PublishRequest(
        title="t",
        markdown="",
        work_dir=tmp_path,
        branch_id="b",
        pr_title="t",
        pr_body="body",
        commit_message="m",
    )
    request.validation_warnings = [f"warning {i}: " + "y" * 1_000 for i in range(300)]
    body = request.pr_body_with_checklist(["Replaces the published post `p`."])
    assert body.index("Replaces the published post") < body.index("warning 0:")
    assert "more item(s) not shown" in body


def test_broken_markers_keep_the_old_body_once() -> None:
    old = f"{PR_BODY_BEGIN}\nold\n{PR_BODY_BEGIN}\nmine"
    body = KeptPrText.of(old).body("new")
    assert body.startswith(f"{PR_BODY_BEGIN}\nnew\n{PR_BODY_END}")
    assert body.count(PR_BODY_BEGIN) == 1 and body.count(PR_BODY_END) == 1
    assert body.endswith(f"{PREVIOUS_DESCRIPTION}\n\nold\n\nmine\n")
    assert KeptPrText.of(None).body("new") == f"{PR_BODY_BEGIN}\nnew\n{PR_BODY_END}"


def test_a_tick_carries_over_only_when_the_whole_item_is_unchanged() -> None:
    kept = KeptPrText.of(
        "<!-- scholar-lens:begin -->\n- [x] two\n  lines\n- [X] other\n"
        "<!-- scholar-lens:end -->"
    )
    body = kept.body("- [ ] two\n  lines\n- [ ] two\n  changed\n- [ ] other")
    assert "- [x] two\n  lines\n- [ ] two\n  changed\n- [x] other" in body


def test_s3_folders_have_one_layout() -> None:
    assert s3_post_folder("p/") == "p/posts"
    assert s3_post_folder("", "d1") == "posts/drafts/d1"
    assert s3_images_folder("p", "p/posts", "s") == "p/assets/images"
    assert s3_images_folder("p", "p/posts/drafts/d1", "s") == (
        "p/posts/drafts/d1/blog-images/s"
    )
    assert s3_images_folder("", s3_rejected_folder(""), "s") == (
        "rejected/blog-images/s"
    )


def test_a_rerun_never_ticks_a_blocking_item() -> None:
    old = KeptPrText.of(
        f"{PR_BODY_BEGIN}\n### Blocking\n- [x] claim check did not run\n\n"
        f"### Review checklist\n- [x] fixed by hand\n{PR_BODY_END}"
    )
    new = old.body(
        "### Blocking\n- [ ] claim check did not run\n\n"
        "### Review checklist\n- [ ] fixed by hand"
    )
    assert "- [ ] claim check did not run" in new
    assert "- [x] fixed by hand" in new


def test_kept_text_is_cut_at_a_blank_line() -> None:
    from scholar_lens.domain.publishing import PR_BODY_MAX_CHARS

    notes = "a note.\n\n" * (PR_BODY_MAX_CHARS // 18)
    fence = "```python\n" + "x = 1\n" * (PR_BODY_MAX_CHARS // 12) + "```"
    kept = KeptPrText.of(f"{PR_BODY_BEGIN}\nold\n{PR_BODY_END}\n\n{notes}{fence}")
    body = kept.body("new")
    assert len(body) <= PR_BODY_MAX_CHARS
    assert "a note." in body and "```python" not in body


def test_a_cut_inside_a_code_block_closes_it() -> None:
    from scholar_lens.domain.publishing import PR_BODY_MAX_CHARS

    code = "```python\n" + "x = 1\n\n" * (PR_BODY_MAX_CHARS // 7) + "```"
    body = KeptPrText.of(f"{PR_BODY_BEGIN}\nold\n{PR_BODY_END}\n\n{code}").body("new")
    assert len(body) <= PR_BODY_MAX_CHARS
    assert body.count("```") % 2 == 0


@pytest.mark.parametrize(
    ("item", "shown"),
    [
        ("uses @app.get here", "uses `@app.get` here"),
        ("install @types/node", "install `@types/node`"),
        ("already `@app.get` quoted", "already `@app.get` quoted"),
        ("mail me at a@b.io", "mail me at a@b.io"),
        ("ask @octo-org/team", "ask `@octo-org/team`"),
    ],
)
def test_checklist_items_notify_no_one(item: str, shown: str) -> None:
    from scholar_lens.domain.publishing import with_review_checklist

    assert f"- [ ] {shown}" in with_review_checklist("body", [item])


def test_a_cut_inside_inline_code_still_quiets_its_mentions() -> None:
    from scholar_lens.domain.publishing import with_review_checklist

    item = (
        "word " * 54
        + "see `@router.get('/items') async def handler(item_id: int)` here"
    )
    body = with_review_checklist("body", [item])
    line = next(row for row in body.splitlines() if row.startswith("- [ ]"))
    assert len(line) < len(item)  # the cut fell inside the code span
    assert "`@router.get`" in line
    assert "\\`" in line  # the unpaired backtick opens no span


def test_a_double_backtick_span_stays_code() -> None:
    from scholar_lens.domain.publishing import with_review_checklist

    body = with_review_checklist("body", ["use `` a`b `` here @foo"])
    assert "- [ ] use `` a`b `` here `@foo`" in body


@pytest.mark.parametrize(
    ("item", "shown"),
    [
        ("see `foo\n@bar` here", "see `foo\n@bar` here"),
        ("``a```b`` @x", "``a```b`` `@x`"),
        ("`` a`b `` @x", "`` a`b `` `@x`"),
    ],
)
def test_a_code_span_is_kept_whatever_it_holds(item: str, shown: str) -> None:
    from scholar_lens.domain.publishing import _quiet_mentions

    assert _quiet_mentions(item) == shown


def test_unclosed_backtick_runs_take_linear_time() -> None:
    import time

    from scholar_lens.domain.publishing import _quiet_mentions

    start = time.process_time()
    _quiet_mentions("`a" + "``" * 40 + "b @x")
    assert time.process_time() - start < 0.5
