"""
Question-generator node.

Same principle as the chess project: we do NOT ask the LLM "who is the greatest,
era-adjusted?" (which invites a fabricated, confident number). We ask it to
propose which *normalisation assumptions and comparisons* are worth testing.
The statistics engine then computes each one. The LLM widens the space of
questions; deterministic computation answers them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import llm

# The assumptions the engine can actually compute. The LLM must choose from
# these -- it cannot invent a metric the engine can't verify.
KNOWN_ASSUMPTIONS = {
    "raw_z": "z-score vs the full era cohort",
    "elite_z": "z-score vs elite peers only (avg >= threshold)",
    "conditions_z": "z-score after an explicit era-conditions multiplier",
    "percentile": "percentile within the era cohort",
}


@dataclass
class CompareQuestion:
    text: str
    players: list[str]
    assumptions: list[str] = field(default_factory=lambda: list(KNOWN_ASSUMPTIONS))


_SYSTEM = (
    "You design cross-era cricket comparisons. You do NOT compute or state any "
    "statistic yourself -- a separate engine does. Your job is to propose which "
    "COMPARISONS and which NORMALISATION ASSUMPTIONS to test, so the engine can "
    "answer them. Emphasise that a fair comparison must show sensitivity: the "
    f"engine supports these assumptions only: {list(KNOWN_ASSUMPTIONS)}."
)


def _fallback(players: list[str]) -> list[CompareQuestion]:
    return [
        CompareQuestion(
            text=(f"How does {players[0]}'s standing change across every "
                  "assumption (full cohort vs elite-only vs conditions-adjusted)?"),
            players=[players[0]],
        ),
        CompareQuestion(
            text=("Which players survive as outliers under the STRICTEST "
                  "assumption (elite cohort), not just the raw one?"),
            players=players,
        ),
    ]


def generate_questions(players: list[str]) -> tuple[list[CompareQuestion], str]:
    if not llm.available():
        return _fallback(players), "fallback"
    try:
        prompt = (
            f"Players available for comparison: {players[:20]}.\n"
            "Propose 4-6 comparison questions. Return a JSON list of objects with "
            "keys 'text' (question), 'players' (subset of the list), and "
            "'assumptions' (subset of "
            f"{list(KNOWN_ASSUMPTIONS)})."
        )
        raw = llm.complete_json(_SYSTEM, prompt)
        qs = []
        for o in raw:
            asn = [a for a in o.get("assumptions", []) if a in KNOWN_ASSUMPTIONS]
            qs.append(CompareQuestion(
                text=o["text"],
                players=[p for p in o.get("players", []) if p in players] or players[:1],
                assumptions=asn or list(KNOWN_ASSUMPTIONS),
            ))
        return (qs or _fallback(players)), ("llm" if qs else "fallback")
    except Exception:
        return _fallback(players), "fallback"
