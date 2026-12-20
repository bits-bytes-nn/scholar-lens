"""Markdown table cells."""

from __future__ import annotations

import re

_MATH_SPAN = re.compile(r"\$\$.+?\$\$", re.DOTALL)

# A table's delimiter row, the one rule of every table check: cells of at
# least one dash with an optional colon at either end, split by pipes, and
# a pipe somewhere ("| --- | :-: |", "|:--|--:|", "--- | ---", "|-|"), as GFM
# reads it. A lone "---" is a rule here; the blog's lint (lint-posts.rb
# ``table_start?``) also takes one under a "|" line as a delimiter, which a
# post never writes (a rule needs a blank line before it to be one).
TABLE_DELIMITER = re.compile(
    r"^[ \t]*(?=[^\n]*\|)\|?[ \t]*:?-+:?[ \t]*(?:\|[ \t]*:?-+:?[ \t]*)*\|?[ \t]*$"
)


def escape_cell_pipes(cell: str) -> str:
    """Make a table cell pipe-safe without changing its meaning: prose pipes are
    escaped (``\\|``); inside ``$$…$$`` a norm ``\\|`` becomes ``\\Vert`` and a
    bare ``|`` becomes ``\\vert`` (escaping them would turn ``|x|`` into a norm
    or ``\\|W\\|`` into a line break)."""
    out, pos = [], 0
    for m in _MATH_SPAN.finditer(cell):
        out.append(cell[pos : m.start()].replace("|", "\\|"))
        math = m.group(0).replace("\\|", "\\Vert ")
        out.append(re.sub(r"(?<!\\)\|", r"\\vert ", math))
        pos = m.end()
    out.append(cell[pos:].replace("|", "\\|"))
    return "".join(out)
