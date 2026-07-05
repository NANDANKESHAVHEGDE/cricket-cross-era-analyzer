import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from src.data import load
from src.normalize import evaluate_player, cohorts, zscore, elite_cohort
from src.graph import run
from src.evaluate import grounding_report

CSV = os.path.join(os.path.dirname(__file__), "..", "data", "batting_sample.csv")


def test_load():
    df = load(CSV)
    assert len(df) > 100 and set(["player","era","batting_average","innings"]) <= set(df.columns)


def test_zscore_sensitivity():
    """The outlier's z must DROP when restricted to the elite cohort -- the whole
    point about assumption sensitivity."""
    df = load(CSV)
    r = evaluate_player(df, "1930s_OUTLIER_ref")
    assert r["raw_z"] is not None and r["elite_z"] is not None
    assert r["raw_z"] > r["elite_z"]          # elite pool shrinks the gap
    assert r["z_range"] > 0                    # verdict is assumption-dependent
    assert r["percentile"] == 100.0


def test_percentile_bounds():
    df = load(CSV)
    for p in df["player"].sample(5, random_state=1):
        r = evaluate_player(df, p)
        assert 0.0 <= r["percentile"] <= 100.0


def test_pipeline_grounded():
    state = run(CSV, ["1930s_OUTLIER_ref", "2010s_P00"], conditions_factors={"1930s": 0.9})
    rep = grounding_report(state["report"], state["resolved"])
    assert rep.passed(), f"unverified numbers leaked: {rep.unverified}"
