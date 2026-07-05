# Cricket Cross-Era Analyzer — *comparing generations, honestly*

Was a batting record from the 1930s "better" than one from the 2010s? Raw
averages can't answer that — the value of a run changed. The standard fix is to
express each player relative to their **contemporaries** (a z-score within their
era). But there is no single right way to do it, and that is the whole point of
this tool.

Like its sibling [chess-prep-agent](../chess-prep-agent), the design rule is
strict: **the language model never computes or states a statistic.** It only
proposes *which normalisation assumptions and comparisons to test*. A
deterministic statistics engine computes every number; the model then narrates
only those verified values. A grounding harness fails the build if any
unverified number appears in the report.

## The idea it makes concrete

"Inflation-adjusting" a sporting record actually bundles two forces that pull in
opposite directions — the metric inflating (flatter pitches, better bats) and
the field deepening (tougher average opponent). Standardising against
contemporaries handles the first cleanly; the second is genuinely contestable.
So the honest output is not a single ranking but a **sensitivity analysis**: the
same player can land at very different z-scores depending on the comparator pool
and conditions adjustment you choose. (In the real historical debate, one famous
average has been placed anywhere from roughly 4.4 to 9 standard deviations above
the mean using different-but-defensible methods.) This tool surfaces that spread
instead of hiding it.

## Pipeline

```
 data ──► generate_questions ──► resolve ──► write_report
          (LLM: proposes         (stats      (LLM: narrates
           assumptions &          engine:      verified numbers
           comparisons)           ground       only)
                                   truth)
```

Orchestrated with **LangGraph**; models routed via **LiteLLM** (swappable
provider, runs in deterministic fallback with no key).

## Assumptions the engine computes

| Assumption | Meaning |
|------------|---------|
| `raw_z` | z-score vs the full era cohort |
| `elite_z` | z-score vs elite peers only (avg ≥ threshold) — shrinks the pool, usually lowers an outlier |
| `conditions_z` | z-score after an **explicit, stated** era-conditions multiplier (no hidden fudge) |
| `percentile` | rank within the era cohort |
| `z_range` | how far the verdict swings across assumptions — the fragility signal |

## Quickstart

```bash
pip install -r requirements.txt

# Runs out of the box on bundled synthetic data (no API key needed).
python app.py --players 1930s_OUTLIER_ref 2010s_P00 --discount 0.9
```

Example (bundled data): a player at raw average 99.94 scores **z=3.92** against
the full cohort but only **z=1.0** against elite peers — the verdict swings by
**2.92** depending purely on the assumption. That spread *is* the answer.

## Using real data

The bundled `data/batting_sample.csv` is **synthetic** — names are generated and
one reference outlier is seeded at the well-known value 99.94 purely to
demonstrate the machinery. No real player's real statistics are asserted here.
For real analysis, supply a CSV with columns `player, era, batting_average,
innings` built from a public source such as ESPNcricinfo Statsguru or a
[Cricsheet](https://cricsheet.org/) export.

## Grounding guarantee, tested

`src/evaluate.py` checks every number in the report against the engine's
computed values; `tests/test_core.py` fails the build on any unverified number,
and separately asserts the sensitivity property (an outlier's elite-cohort
z-score must be lower than its full-cohort z-score).

```bash
pytest -q     # 4 tests, no API key required
```

## Honest limitations

- **Synthetic data by default** — conclusions on the bundled file are
  illustrative only.
- **Cross-era z-scores assume comparable distributions.** A z of +2 in a shallow
  old field and a deep modern field may not represent the same achievement; the
  tool exposes this tension via `z_range` rather than pretending to resolve it.
- **Conditions multipliers are inputs, not truths** — the tool forces you to
  *state* your assumption, which is the honest posture, but it can't tell you the
  "correct" factor. That is a judgement, and the report says so.
