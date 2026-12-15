"""Each evidence reader's cache version is pinned to its prompt and the
evidence schema: cached evidence is keyed by the version, not the prompt, so
an edit to either must decide whether the old evidence still means the same.

When this test fails: if the change alters what the reader records (or how),
bump the engine's reader version; either way, update the pin below.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from scholar_lens.application import guide_engine, paper_engine, survey_engine
from scholar_lens.domain.evidence import Evidence
from scholar_lens.domain.prompts import guide_evidence, paper_evidence, survey_evidence

# engine -> (reader version, sha256[:16] of its reader prompt, of the schema)
PINS = {
    "survey": (11, "08fc5d99f0c9218e", "9e1d70931cb9d06c"),
    "guide": (9, "cb901903f8f6a33b", "9e1d70931cb9d06c"),
    "paper": (5, "b4e07a381f0415ec", "9e1d70931cb9d06c"),
}

CURRENT = {
    "survey": (survey_engine.READER_VERSION, survey_evidence.READER_SYSTEM),
    "guide": (guide_engine.GUIDE_READER_VERSION, guide_evidence.READER_SYSTEM),
    "paper": (paper_engine.PAPER_READER_VERSION, paper_evidence.READER_SYSTEM),
}


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


@pytest.mark.parametrize("engine", sorted(PINS))
def test_the_reader_version_was_decided_for_this_prompt_and_schema(
    engine: str,
) -> None:
    version, prompt = CURRENT[engine]
    schema = json.dumps(Evidence.model_json_schema(), sort_keys=True)
    assert (version, _digest(prompt), _digest(schema)) == PINS[engine], (
        f"The {engine} reader's prompt, evidence schema or version changed: "
        "bump its reader version if cached evidence no longer means the same, "
        "then update PINS in this test (a pydantic upgrade can change how the "
        "schema is written without changing its meaning: then only update PINS)."
    )
