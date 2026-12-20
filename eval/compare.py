"""Unblind a pairwise evaluation run and count it (eval/JUDGE.md, section 0).

    poetry run python -m eval.compare eval/runs/<name> [--set eval/sets/baseline.yaml]

The run directory holds ``blind-mapping.json`` ({"<item>/X": "<version>",
"<item>/Y": "<version>"}) and one judgment file per session,
``<item>[-<session>].json``, each with ``preference.overall`` ("X", "Y" or
"tie") and per-criterion preferences, and ``run.json`` with the models
that wrote the posts ({"writer_models": [...]}): a judge must be another
model. Only the set's ``confirm`` items decide; others are reported. An
item needs exactly three sessions.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

from scholar_lens.domain.model_registry import MODEL_VENDORS, PROFILE_PREFIXES

SESSIONS = 3
# The decision is a majority over the confirm items: fewer than this cannot
# outvote one noisy item.
MIN_CONFIRM_ITEMS = 3
_PICKS = {"X", "Y", "tie"}
# Cross-region prefixes and vendors a model id may carry ("us.anthropic.…").
_GEO_PREFIXES = PROFILE_PREFIXES
_VENDORS = tuple(f"{v}." for v in MODEL_VENDORS)


def _model(model_id: str) -> str:
    """A model id without its cross-region prefix, vendor, ARN part, version
    suffix ("-v1:0", "-1:0") and context tag ("[1m]"), so a judge and a writer named
    by different routes compare equal.

    Raises:
        ValueError: ``model_id`` is an application inference profile ARN,
            which does not name its model.
    """
    if re.search(r":(?:application-inference-profile|provisioned-model)/", model_id):
        raise ValueError(
            f"{model_id}: name the model, not an application inference profile"
            " or provisioned model"
        )
    value = model_id.rsplit("/", 1)[-1].strip().lower()
    value = re.sub(r"\[[^\]]*\]$", "", value)
    # Bedrock's version suffix: "-v1:0" or, for some vendors, "-1:0" (a bare
    # "-v3" is part of a name like "deepseek-v3").
    value = re.sub(r"-v?\d+:\d+$", "", value)
    head, _, rest = value.partition(".")
    if rest and head in _GEO_PREFIXES:
        value = rest
    for vendor in _VENDORS:
        value = value.removeprefix(vendor)
    return value


def _writer_models(run: Path) -> set[str]:
    """The run's writer models (``run.json``).

    Raises:
        ValueError: No ``run.json`` or no writer model in it.
    """
    path = run / "run.json"
    if not path.exists():
        raise ValueError(
            "run.json is missing: record the writer models "
            '({"writer_models": [...]}) so the judge can be checked against them'
        )
    models = json.loads(path.read_text(encoding="utf-8")).get("writer_models") or []
    if not models:
        raise ValueError("run.json names no writer_models")
    return {_model(str(m)) for m in models}


def _pick(value: object) -> bool:
    return isinstance(value, str) and value in _PICKS


def _judgment(path: Path) -> dict[str, Any] | None:
    """A pairwise judgment file, validated; None for a file that is not one
    (an absolute-score judgment of an older run).

    Raises:
        ValueError: A pairwise judgment without its session, judge model, an
            overall preference or a preference on F (a missing one would
            count as a tie and could never veto).
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    if "preference" not in data or "item" not in data:
        return None
    preference = data["preference"]
    problems = [
        name
        for name, ok in (
            ("session", data.get("session") not in (None, "")),
            ("judge_model", bool(data.get("judge_model"))),
            ("preference.overall", _pick(preference.get("overall"))),
            (
                "preference.per_criterion.F",
                _pick((preference.get("per_criterion") or {}).get("F")),
            ),
        )
        if not ok
    ]
    if problems:
        raise ValueError(f"{path.name}: missing or invalid {', '.join(problems)}")
    return data


def _sessions(run: Path) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    for path in sorted(run.glob("*.json")):
        if path.name == "blind-mapping.json":
            continue
        data = _judgment(path)
        if data is None:
            continue
        key = (data["item"], str(data["session"]))
        if key in seen:
            raise ValueError(f"{path.name}: session {key[1]} of {key[0]} twice")
        seen.add(key)
        out[data["item"]].append(data)
    return out


def confirm_items(eval_set: Path) -> set[str]:
    """The set's items marked ``split: confirm``."""
    items = yaml.safe_load(eval_set.read_text(encoding="utf-8"))["items"]
    return {name for name, item in items.items() if item.get("split") == "confirm"}


def _version(mapping: dict[str, str], item: str, pick: str) -> str:
    if pick not in _PICKS or (pick != "tie" and f"{item}/{pick}" not in mapping):
        raise ValueError(f"{item}: preference {pick!r} is not in the blind mapping")
    return "tie" if pick == "tie" else mapping[f"{item}/{pick}"]


def compare(run: Path, confirm: set[str]) -> dict[str, Any]:
    """Per item: the sessions' votes by version and the item's winner (two
    of three sessions, else a tie), and whether a version lost on F; then
    the totals and the decision over the ``confirm`` items.

    Raises:
        ValueError: fewer than ``MIN_CONFIRM_ITEMS`` confirm items, a confirm
            item not judged, an item without exactly three distinct sessions,
            a judgment missing a field (:func:`_judgment`), a preference
            the mapping does not resolve, no recorded writer model, or a
            judge that is one of the writer models (JUDGE.md).
    """
    mapping = json.loads((run / "blind-mapping.json").read_text(encoding="utf-8"))
    items: dict[str, Any] = {}
    totals: Counter[str] = Counter()
    lost_on_f: set[str] = set()
    if len(confirm) < MIN_CONFIRM_ITEMS:
        raise ValueError(
            f"{len(confirm)} confirm item(s); a decision needs {MIN_CONFIRM_ITEMS}"
        )
    judged = _sessions(run)
    if missing := sorted(confirm - set(judged)):
        raise ValueError(f"confirm items not judged: {', '.join(missing)}")
    writers = _writer_models(run)
    judges = {str(j["judge_model"]) for js in judged.values() for j in js}
    if same := sorted(j for j in judges if _model(j) in writers):
        raise ValueError(
            f"judge model(s) {', '.join(same)} also wrote the posts: "
            "judge on another model (JUDGE.md)"
        )
    for item, sessions in judged.items():
        if len(sessions) != SESSIONS:
            raise ValueError(f"{item}: {len(sessions)} sessions, need {SESSIONS}")
        votes: Counter[str] = Counter()
        f_votes: Counter[str] = Counter()
        for judgment in sessions:
            preference = judgment["preference"]
            votes[_version(mapping, item, preference["overall"])] += 1
            f_pick = preference["per_criterion"]["F"]
            f_votes[_version(mapping, item, f_pick)] += 1
        need = len(sessions) // 2 + 1
        winner = next((v for v, n in votes.items() if v != "tie" and n >= need), "tie")
        f_winner = next(
            (v for v, n in f_votes.items() if v != "tie" and n >= need), "tie"
        )
        decides = item in confirm
        if decides and f_winner != "tie":
            versions = {mapping[f"{item}/X"], mapping[f"{item}/Y"]}
            lost_on_f |= versions - {f_winner}
        if decides:
            totals[winner] += 1
        items[item] = {
            "decides": decides,
            "sessions": len(sessions),
            "votes": dict(votes),
            "winner": winner,
            "f_winner": f_winner,
        }
    names = sorted(set(mapping.values()))
    decided = [
        v
        for v in names
        if totals[v] > max((totals[o] for o in names if o != v), default=0)
        and v not in lost_on_f
    ]
    return {
        "items": items,
        "totals": dict(totals),
        "lost_on_f": sorted(lost_on_f),
        "judge_models": sorted(judges),
        "writer_models": sorted(writers),
        "decision": decided[0] if decided else "no measurable difference",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--set", type=Path, default=Path("eval/sets/baseline.yaml"), dest="eval_set"
    )
    args = parser.parse_args(argv)
    result = compare(args.run, confirm_items(args.eval_set))
    json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
