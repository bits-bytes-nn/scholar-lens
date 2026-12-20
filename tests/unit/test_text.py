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


@_pytest.mark.parametrize(
    ("text", "sentences"),
    [
        (
            "Hoffmann et al. 연구에 따르면 중요하다. 다음이다.",
            ["Hoffmann et al. 연구에 따르면 중요하다.", "다음이다."],
        ),
        (
            "양자화, 가지치기 etc. 다양한 기법이 있다.",
            ["양자화, 가지치기 etc. 다양한 기법이 있다."],
        ),
        ("Hu et al. LoRA freezes weights.", ["Hu et al. LoRA freezes weights."]),
        ("Cf. Table 2 shows it.", ["Cf. Table 2 shows it."]),
        ("It beats GPT-4 vs. 86.4 e.g. here.", ["It beats GPT-4 vs. 86.4 e.g. here."]),
        (
            "We prune, quantize etc. The next step runs.",
            ["We prune, quantize etc.", "The next step runs."],
        ),
        ("첫 문장이다. 둘째 문장이다!", ["첫 문장이다.", "둘째 문장이다!"]),
    ],
)
def test_split_sentences(text: str, sentences: list[str]) -> None:
    from scholar_lens.domain.text import first_sentence, split_sentences

    assert split_sentences(text) == sentences
    assert first_sentence(text) == sentences[0]
