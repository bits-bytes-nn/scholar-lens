"""The pairwise decision rule (eval/JUDGE.md, section 0)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from eval.compare import compare, confirm_items

_MAPPING = {
    "a/X": "new",
    "a/Y": "old",
    "b/X": "old",
    "b/Y": "new",
    "c/X": "new",
    "c/Y": "old",
    "d/X": "old",
    "d/Y": "new",
}


def _judge(
    run: Path, item: str, number: int, overall: str, f: str = "tie", **extra: Any
) -> Path:
    data = {
        "item": item,
        "session": number,
        "judge_model": "judge-model",
        "preference": {"overall": overall, "per_criterion": {"F": f}},
        **extra,
    }
    path = run / f"{item}-{number}.json"
    path.write_text(json.dumps(data))
    return path


def _run(tmp_path: Path, picks: dict[str, list[str]]) -> Path:
    (tmp_path / "blind-mapping.json").write_text(json.dumps(_MAPPING))
    (tmp_path / "run.json").write_text(json.dumps({"writer_models": ["writer"]}))
    for item, sessions in picks.items():
        for s, pick in enumerate(sessions):
            _judge(tmp_path, item, s, pick)
    return tmp_path


def test_two_of_three_sessions_decide_an_item_and_an_f_loss_vetoes(
    tmp_path: Path,
) -> None:
    run = _run(
        tmp_path,
        {
            "a": ["X", "X", "Y"],  # new 2, old 1
            "b": ["Y", "tie", "X"],  # new 1, old 1, tie 1
            "c": ["tie", "tie", "X"],  # no majority
        },
    )
    out = compare(run, {"a", "b", "c"})
    assert out["items"]["a"]["winner"] == "new"
    assert out["items"]["b"]["winner"] == "tie"
    assert out["decision"] == "new"
    assert out["judge_models"] == ["judge-model"]
    for s in range(3):  # new loses item b on F in every session
        _judge(run, "b", s, "tie", f="X")
    assert compare(run, {"a", "b", "c"})["decision"] == "no measurable difference"


def test_only_confirm_items_decide_and_bad_runs_fail(tmp_path: Path) -> None:
    run = _run(
        tmp_path,
        {"a": ["X"] * 3, "b": ["tie"] * 3, "c": ["tie"] * 3, "d": ["X"] * 3},
    )
    (run / "e-0.json").write_text(json.dumps({"item": "e", "score": 7}))  # legacy
    out = compare(run, {"a", "b", "c"})
    assert out["decision"] == "new"  # old's win on d does not count
    assert out["items"]["d"]["decides"] is False and "e" not in out["items"]
    with pytest.raises(ValueError, match="not judged: z"):
        compare(run, {"a", "b", "z"})
    with pytest.raises(ValueError, match="a decision needs 3"):
        compare(run, {"a", "b"})
    _judge(run, "d", 3, "X")
    with pytest.raises(ValueError, match="4 sessions"):
        compare(run, {"a", "b", "c"})
    (run / "d-3.json").unlink()
    (run / "d-copy.json").write_text((run / "d-2.json").read_text())
    (run / "d-1.json").unlink()
    with pytest.raises(ValueError, match="session 2 of d twice"):
        compare(run, {"a", "b", "c"})


@pytest.mark.parametrize(
    "broken",
    [
        {"session": None},
        {"judge_model": ""},
        {"preference": {"per_criterion": {"F": "X"}}},  # no overall
        {"preference": {"overall": "X"}},  # no F: would count as a tie
        {"preference": {"overall": "Z", "per_criterion": {"F": "X"}}},
        # An older run's per-criterion scores, not a preference.
        {"preference": {"overall": "X", "per_criterion": {"F": {"X": 8, "Y": 7}}}},
    ],
)
def test_a_malformed_judgment_fails_instead_of_counting_as_a_tie(
    tmp_path: Path, broken: dict[str, Any]
) -> None:
    run = _run(tmp_path, {"a": ["X"] * 3, "b": ["X"] * 3, "c": ["X"] * 3})
    _judge(run, "a", 0, "X", **broken)
    with pytest.raises(ValueError, match="missing or invalid"):
        compare(run, {"a", "b", "c"})


def test_the_baseline_set_has_confirm_items() -> None:
    assert {"review-mamba", "review-flashattention2", "review-kan"} <= confirm_items(
        Path("eval/sets/baseline.yaml")
    )


def test_an_item_needs_exactly_three_sessions(tmp_path: Path) -> None:
    run = _run(tmp_path, {"a": ["X"] * 2, "b": ["X"] * 3, "c": ["X"] * 3})
    with pytest.raises(ValueError, match="2 sessions"):
        compare(run, {"a", "b", "c"})


def test_a_tie_in_items_won_adopts_nothing(tmp_path: Path) -> None:
    # new wins a, old wins b, c is a tie: no version wins more items.
    run = _run(tmp_path, {"a": ["X"] * 3, "b": ["X"] * 3, "c": ["tie"] * 3})
    assert compare(run, {"a", "b", "c"})["decision"] == "no measurable difference"


def test_an_f_loss_on_a_dev_item_does_not_veto(tmp_path: Path) -> None:
    run = _run(
        tmp_path,
        {"a": ["X"] * 3, "b": ["tie"] * 3, "c": ["tie"] * 3, "d": ["tie"] * 3},
    )
    for n in range(3):  # new ("Y" on d) loses dev item d on F
        _judge(run, "d", n, "tie", f="X")
    out = compare(run, {"a", "b", "c"})
    assert out["decision"] == "new" and out["lost_on_f"] == []


def test_the_judge_must_not_be_a_writer_model(tmp_path: Path) -> None:
    run = _run(tmp_path, {i: ["X", "X", "Y"] for i in "abc"})
    confirm = set("abc")
    assert compare(run, confirm)["writer_models"] == ["writer"]
    # The same model through a cross-region profile is the same model.
    (run / "run.json").write_text(
        json.dumps({"writer_models": ["anthropic.judge-model"]})
    )
    with pytest.raises(ValueError, match="also wrote the posts"):
        compare(run, confirm)
    (run / "run.json").unlink()
    with pytest.raises(ValueError, match="run.json is missing"):
        compare(run, confirm)


@pytest.mark.parametrize(
    "writer",
    [
        "us.anthropic.claude-opus-5-5",
        "anthropic.claude-opus-5-5-v1:0",
        "claude-opus-5-5[1m]",
        "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-opus-5-5-v1:0",
    ],
)
def test_one_model_named_by_any_route_compares_equal(writer: str) -> None:
    from eval.compare import _model

    assert _model(writer) == _model("global.anthropic.claude-opus-5-5")


def test_an_application_profile_names_no_model() -> None:
    from eval.compare import _model

    with pytest.raises(ValueError, match="application inference profile"):
        _model("arn:aws:bedrock:ap-northeast-2:1:application-inference-profile/abc")


def test_version_suffixes_without_v_and_names_with_v() -> None:
    from eval.compare import _model

    assert _model("openai.gpt-oss-120b-1:0") == _model("openai.gpt-oss-120b")
    assert _model("deepseek.deepseek-v3") != _model("deepseek.deepseek-v2")
    with pytest.raises(ValueError, match="provisioned model"):
        _model("arn:aws:bedrock:us-east-1:1:provisioned-model/abc")
