"""Deterministic citation syntax and evidence-ID validation."""
from __future__ import annotations

import re

_VALID = re.compile(r"\[c:(\d+)\]")
_MARKER = re.compile(r"\[c:[^\]]*\]", re.IGNORECASE)


def validate_citations(answer: str, evidence_ids) -> dict:
    """Inspect markers; duplicate valid IDs are collapsed in first-seen order."""
    text = answer or ""
    valid = set()
    for value in evidence_ids or []:
        try:
            valid.add(int(value))
        except (TypeError, ValueError):
            continue
    markers = list(_MARKER.finditer(text))
    found = []
    malformed = []
    for marker in markers:
        match = _VALID.fullmatch(marker.group())
        if match:
            found.append(int(match.group(1)))
        else:
            malformed.append(marker.group())
    unique = list(dict.fromkeys(found))
    unsupported = list(dict.fromkeys(i for i in unique if i not in valid))
    duplicates = list(dict.fromkeys(i for i in found if found.count(i) > 1))
    return {
        "valid_ids": [i for i in unique if i in valid],
        "malformed_markers": malformed,
        "marker_present": bool(markers),
        "unsupported_ids": unsupported,
        "duplicate_ids": duplicates,
        "missing_citations": not found,
        # Coverage means at least one canonical, supported citation exists.
        # Duplicate markers are reported separately to preserve comparability
        # with the original pilot metric.
        "canonical_coverage": bool(found) and not malformed and not unsupported,
    }
