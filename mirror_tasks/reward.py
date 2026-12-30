"""The automatic check: parse the model's answer and compare it with the consensus.

Shared by the baselines, the LLM runner and the training environment, so
every score in this folder uses the same rule.
"""

from __future__ import annotations

import re

STAGES = ["W", "N1", "N2", "N3", "R"]
_TAG = re.compile(r"<stage>\s*([A-Za-z0-9]+)\s*</stage>", re.IGNORECASE)
_ALIASES = {"WAKE": "W", "REM": "R", "S1": "N1", "S2": "N2", "S3": "N3", "S4": "N3"}


def parse_stage(text: str) -> str | None:
    """The stage in the LAST <stage>...</stage> tag, or None.
    CHOICE: no tag means no answer (reward 0), so the format is part of the task."""
    found = _TAG.findall(text or "")
    if not found:
        return None
    s = found[-1].upper()
    s = _ALIASES.get(s, s)
    return s if s in STAGES else None


def stage_reward(completion: str, answer: str) -> float:
    """1.0 if the parsed stage equals the consensus stage, else 0.0.
    CHOICE: no partial credit for 'near misses' (e.g. N1 vs N2) in this first version."""
    return 1.0 if parse_stage(completion) == answer else 0.0


def gave_reasons(completion: str) -> bool:
    """A format check only, not scored for correctness: is there at least one line of
    reasoning before the <stage> tag? Judging whether the reasons are TRUE and support
    the stage (the RAR reward) needs the cleaned expert speech and is later work."""
    before = _TAG.split(completion or "")[0]
    return any(len(l.strip(" -*•\t")) >= 10 for l in before.splitlines())
