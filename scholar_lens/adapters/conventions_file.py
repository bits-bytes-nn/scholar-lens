"""The reference spec of post conventions (``assets/post_conventions.yml``):
the rules of the reference blog (bits-bytes-nn/bits-bytes-nn.github.io) and
the example to copy into your own blog's ``_data/post_conventions.yml``,
which governs your posts. Read for tests, runs without GitHub and the
fallback when the blog cannot be reached."""

from __future__ import annotations

from pathlib import Path

from scholar_lens.domain.conventions import PostConventions

LOCAL_CONVENTIONS_PATH = (
    Path(__file__).resolve().parents[2] / "assets" / "post_conventions.yml"
)


def load_local_conventions(path: Path = LOCAL_CONVENTIONS_PATH) -> PostConventions:
    """The conventions of the reference spec (or of ``path``)."""
    return PostConventions.from_yaml(path.read_text(encoding="utf-8"))
