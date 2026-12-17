import pytest as _pytest


@_pytest.mark.parametrize(
    ("item", "withdrawn"),
    [
        ('"A" — 원문과 맞으므로 차단 사유는 아닙니다. 차단 결함 없음 → none', True),
        ('"A" → 없음', True),
        ('"A" → 원문은 가능성만 말합니다', False),
        ("Section lacks the rank-4 result", False),
    ],
)
def test_an_item_that_answers_itself_none_is_withdrawn(
    item: str, withdrawn: bool
) -> None:
    from scholar_lens.domain.text import withdraws_itself

    assert withdraws_itself(item) is withdrawn
