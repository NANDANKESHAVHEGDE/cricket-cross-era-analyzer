"""
Deterministic cross-era normalisation engine.

This is the ground-truth gate. Given raw batting averages, it expresses each
player relative to their *contemporaries* under several explicit assumptions,
because "era adjustment" has no single right answer -- the number changes with
the choices you make. (Famously, the same batsman has been placed anywhere from
~4.4 to ~9 standard deviations above the mean depending on comparator pool and
conditions adjustments.) The engine's job is to make those choices explicit and
compute each one honestly. No LLM is involved; every number here is derived.
"""
from __future__ import annotations

from dataclasses import dataclass
from statistics import mean, pstdev

import pandas as pd


@dataclass
class EraCohort:
    era: str
    values: list[float]

    @property
    def mean(self) -> float:
        return mean(self.values)

    @property
    def sd(self) -> float:
        return pstdev(self.values) if len(self.values) > 1 else 0.0


def cohorts(df: pd.DataFrame, min_innings: int = 20) -> dict[str, EraCohort]:
    """Build per-era cohorts from qualifying players."""
    q = df[df["innings"] >= min_innings]
    out: dict[str, EraCohort] = {}
    for era, grp in q.groupby("era"):
        out[str(era)] = EraCohort(era=str(era), values=list(grp["batting_average"]))
    return out


def zscore(value: float, cohort: EraCohort) -> float | None:
    if cohort.sd == 0:
        return None
    return (value - cohort.mean) / cohort.sd


def percentile(value: float, cohort: EraCohort) -> float:
    """Fraction of the cohort at or below `value`, as a percentage."""
    n = len(cohort.values)
    below = sum(1 for v in cohort.values if v <= value)
    return 100.0 * below / n if n else 0.0


# ---- Named assumptions ("inflation-adjustment recipes") -------------------- #

def elite_cohort(cohort: EraCohort, threshold: float) -> EraCohort:
    """Restrict the comparator pool to elite players (avg >= threshold).
    Shrinks the pool and typically lowers an outlier's z-score."""
    return EraCohort(era=cohort.era,
                     values=[v for v in cohort.values if v >= threshold])


def conditions_adjust(value: float, era: str, factors: dict[str, float]) -> float:
    """Apply an explicit, documented era-conditions multiplier to a raw average
    (e.g. uncovered pitches, weaker fields). The factor is a *stated assumption*,
    not a hidden fudge -- callers must supply and justify it."""
    return value * factors.get(era, 1.0)


ASSUMPTIONS = ("raw_z", "elite_z", "conditions_z", "percentile")


def evaluate_player(
    df: pd.DataFrame,
    player: str,
    *,
    min_innings: int = 20,
    elite_threshold: float = 50.0,
    conditions_factors: dict[str, float] | None = None,
) -> dict:
    """Compute the player's standing under every assumption. Returns a dict of
    verified numbers plus a sensitivity summary (min/max z across assumptions)."""
    row = df[df["player"] == player]
    if row.empty:
        raise KeyError(f"player not found: {player}")
    value = float(row.iloc[0]["batting_average"])
    era = str(row.iloc[0]["era"])

    coh = cohorts(df, min_innings=min_innings)[era]
    factors = conditions_factors or {}

    results: dict[str, float | None] = {}
    results["raw_average"] = round(value, 2)
    results["era_mean"] = round(coh.mean, 2)
    results["era_sd"] = round(coh.sd, 2)
    results["raw_z"] = _round(zscore(value, coh))
    results["elite_z"] = _round(zscore(value, elite_cohort(coh, elite_threshold)))
    adj = conditions_adjust(value, era, factors)
    results["conditions_adjusted_avg"] = round(adj, 2)
    results["conditions_z"] = _round(zscore(adj, coh))
    results["percentile"] = round(percentile(value, coh), 1)

    zs = [results[k] for k in ("raw_z", "elite_z", "conditions_z") if results[k] is not None]
    results["z_min"] = round(min(zs), 2) if zs else None
    results["z_max"] = round(max(zs), 2) if zs else None
    results["z_range"] = round(max(zs) - min(zs), 2) if zs else None
    return results


def _round(x: float | None) -> float | None:
    return round(x, 2) if x is not None else None
