"""CLI for the cricket cross-era analyzer."""
import argparse
from src.graph import run


def main():
    p = argparse.ArgumentParser(description="LLM-proposes / stats-engine-verifies cross-era analysis")
    p.add_argument("--csv", default="data/batting_sample.csv")
    p.add_argument("--players", nargs="+", required=True, help="players to compare")
    p.add_argument("--discount", type=float, default=None,
                   help="optional conditions multiplier for the earliest era")
    a = p.parse_args()
    factors = {}
    if a.discount is not None:
        factors = {"1930s": a.discount}
    state = run(a.csv, a.players, conditions_factors=factors)
    print(f"\n[questions via: {state['question_source']}]  [report via: {state['report_source']}]\n")
    print(state["report"])


if __name__ == "__main__":
    main()
