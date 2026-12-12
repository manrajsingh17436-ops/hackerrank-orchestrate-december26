# Marketing Agency Budget Review Agent

Deterministic, zero-dependency Python solution for the December 2026 Orchestrate Marketing Budget Review challenge.

## Setup

Requires Python 3.10+ (standard library only, zero external packages).

## Reproduce `output.csv`

From the repository root (with `dataset/` present):

```bash
python3 code/main.py --dataset-dir dataset --requests dataset/marketing_requests.csv --output output.csv
```

## Run Evaluation

```bash
python3 code/main.py --dataset-dir dataset --requests dataset/sample_marketing_requests.csv --output sample_pred.csv
python3 code/evaluation/main.py \
  --requests dataset/marketing_requests.csv \
  --output output.csv \
  --sample-pred sample_pred.csv \
  --sample-gold dataset/sample_output.csv \
  --eval-md code/evaluation/evaluation.md \
  --usage-md code/evaluation/usage_report.md
```

## How It Works

1. **Temporal Evidence Filtering (`as_of` cutoff):** Loads all 8 SQLite databases (`case_scopes`, `ads`, `delivery_report`, `outcome_reports`, `secondary_reports`, `ad_limits`, `ab_tests`, `video_segment_metrics`) and filters every delivery, report, limit, and comparison strictly to `<= as_of`.
2. **Guardrail & Objective Verification:** Computes `cost_per_outcome`, `max_confirmed_outcomes`, and `net_value` (including per-ad signed contribution terms, full-budget reservation alternatives, and offer credits), checks `secondary_metric` against `secondary_operator` and `secondary_limit_pct`, and blocks pending, unavailable, or non-compliant variants.
3. **Constrained Allocation & Unallocated Reserve:** Greedily allocates budget across eligible passing variants respecting `budget_usd`, `case_scopes.max_spend_usd`, `ad_limits.max_spend_usd`, and question-level minimum outcome floors, leaving unsupported spend unallocated.
4. **Comparisons & Video Creative Edits:** Analyzes completed `ab_tests` and inspects `video_segment_metrics` to recommend high-CTA opening-shot edits and controlled follow-up tests.
5. **Reproducibility & Cost:** 100% deterministic, 0 external API calls, $0.00 model cost.
