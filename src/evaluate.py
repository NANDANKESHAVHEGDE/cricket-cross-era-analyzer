"""
Grounding harness (same guarantee as the chess project): every number in the
generated report must trace back to an engine-computed value.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Match only STANDALONE numbers: not embedded in an identifier. The word/dot
# boundaries on both sides drop years baked into player names ("1930s_P00" ->
# neither 1930 nor 193 nor 00) while keeping real stats like "3.92" or "100.0".
_NUM_RE = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?![\w.])")
_TRIVIAL = set(range(0, 13))


def _numbers(text: str) -> set[float]:
    out: set[float] = set()
    for m in _NUM_RE.findall(text):
        try:
            out.add(round(float(m), 1))
        except ValueError:
            pass
    return out


def verified_numbers(resolved) -> set[float]:
    ok: set[float] = set()
    for block in resolved:
        for r in block["results"]:
            for v in r.values():
                if isinstance(v, (int, float)):
                    ok.add(round(float(v), 1))
                    ok.add(round(abs(float(v)), 1))
    return ok


@dataclass
class GroundingReport:
    total_numeric_claims: int
    unverified: list[float]

    @property
    def grounded_ratio(self) -> float:
        if self.total_numeric_claims == 0:
            return 1.0
        return 1 - len(self.unverified) / self.total_numeric_claims

    def passed(self, threshold: float = 1.0) -> bool:
        return self.grounded_ratio >= threshold


def grounding_report(report_text: str, resolved) -> GroundingReport:
    verified = verified_numbers(resolved)
    claims = {n for n in _numbers(report_text) if n not in _TRIVIAL}
    unverified = sorted(n for n in claims if n not in verified)
    return GroundingReport(total_numeric_claims=len(claims), unverified=unverified)
