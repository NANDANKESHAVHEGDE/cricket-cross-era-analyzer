"""
Resolver + explainer + LangGraph orchestration for the cricket analyzer.

    data ──► generate_questions (LLM) ──► resolve (stats engine) ──► report (LLM)

Only generate and report touch the LLM. The resolve node is the deterministic
gate: it computes every requested normalisation from the data.
"""
from __future__ import annotations

from typing import Any, TypedDict

import pandas as pd
from langgraph.graph import END, StateGraph

from . import llm, questions
from .data import load
from .normalize import evaluate_player


# ---- resolver (deterministic) --------------------------------------------- #

def resolve(df: pd.DataFrame, qs, conditions_factors) -> list[dict]:
    """For each question, compute the engine result for each named player."""
    resolved = []
    for q in qs:
        rows = []
        for p in q.players:
            try:
                res = evaluate_player(df, p, conditions_factors=conditions_factors)
            except KeyError:
                continue
            rows.append({"player": p, **{k: res[k] for k in
                         ("raw_average", "raw_z", "elite_z", "conditions_z",
                          "percentile", "z_range")}})
        resolved.append({"question": q.text, "results": rows})
    return resolved


# ---- explainer (LLM, verified facts only) --------------------------------- #

_SYSTEM = (
    "You write a cross-era cricket analysis. You are given comparisons already "
    "COMPUTED by an engine (z-scores under several assumptions, percentiles, and "
    "the z_range showing how much the verdict swings). Narrate ONLY these numbers. "
    "Never invent a statistic. The key message to convey: a claim is only as "
    "strong as its assumption, and a large z_range means the ranking is fragile."
)


def _report_fallback(resolved) -> str:
    out = ["# Cross-era analysis (engine-verified)\n"]
    for block in resolved:
        out.append(f"## {block['question']}")
        for r in block["results"]:
            out.append(
                f"- **{r['player']}**: avg {r['raw_average']}, "
                f"raw z={r['raw_z']}, elite z={r['elite_z']}, "
                f"conditions z={r['conditions_z']}, pctile {r['percentile']} "
                f"(z swings by {r['z_range']} across assumptions)"
            )
        out.append("")
    out.append("> Every number above is computed by the stats engine; the "
               "language model only arranges them.")
    return "\n".join(out)


def report(resolved) -> tuple[str, str]:
    if not llm.available():
        return _report_fallback(resolved), "fallback"
    try:
        facts = "\n".join(
            f"Q: {b['question']}\n" +
            "\n".join(f"  {r}" for r in b["results"]) for b in resolved
        )
        return llm.complete(_SYSTEM, facts, temperature=0.3), "llm"
    except Exception:
        return _report_fallback(resolved), "fallback"


# ---- graph ---------------------------------------------------------------- #

class State(TypedDict, total=False):
    csv_path: str
    players: list[str]
    conditions_factors: dict
    df: Any
    questions: list
    question_source: str
    resolved: list
    report: str
    report_source: str


def _n_data(s: State) -> State:
    df = load(s["csv_path"])
    return {"df": df}


def _n_questions(s: State) -> State:
    qs, src = questions.generate_questions(s["players"])
    return {"questions": qs, "question_source": src}


def _n_resolve(s: State) -> State:
    return {"resolved": resolve(s["df"], s["questions"], s.get("conditions_factors", {}))}


def _n_report(s: State) -> State:
    text, src = report(s["resolved"])
    return {"report": text, "report_source": src}


def build_graph():
    g = StateGraph(State)
    for name, fn in [("data", _n_data), ("questions", _n_questions),
                     ("resolve", _n_resolve), ("report", _n_report)]:
        g.add_node(name, fn)
    g.set_entry_point("data")
    g.add_edge("data", "questions")
    g.add_edge("questions", "resolve")
    g.add_edge("resolve", "report")
    g.add_edge("report", END)
    return g.compile()


def run(csv_path, players, conditions_factors=None) -> State:
    return build_graph().invoke(
        {"csv_path": csv_path, "players": players,
         "conditions_factors": conditions_factors or {}}
    )
