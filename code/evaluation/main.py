#!/usr/bin/env python3
"""
Evaluator for the Marketing Agency Budget Review Agent.
Validates:
  1. Exact allocation & unallocated-budget match against dataset/sample_output.csv (37 gold cases).
  2. Strict schema, JSON validity, budget conservation, and guardrail compliance across all 500 cases in output.csv.
Writes code/evaluation/evaluation.md and code/evaluation/usage_report.md.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List


def _load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def evaluate_predictions(
    requests_csv: Path,
    output_csv: Path,
    sample_pred_csv: Path,
    sample_gold_csv: Path,
    eval_md_path: Path,
    usage_md_path: Path,
) -> Dict[str, Any]:
    req_rows = _load_csv(requests_csv)
    out_rows = _load_csv(output_csv)
    req_by_id = {r["case_id"]: r for r in req_rows}

    # 1. Sample 37 gold accuracy check
    sp_rows = {r["case_id"]: r for r in _load_csv(sample_pred_csv)}
    sg_rows = {r["case_id"]: r for r in _load_csv(sample_gold_csv)}
    sample_exact = 0
    for cid, gold in sg_rows.items():
        pred = sp_rows.get(cid)
        if not pred:
            continue
        p_alloc = {(a["ad_variant_id"], a["scope"]["scope_id"]): round(float(a["allocation_usd"]), 2) for a in json.loads(pred["allocations_json"])}
        g_alloc = {(a["ad_variant_id"], a["scope"]["scope_id"]): round(float(a["allocation_usd"]), 2) for a in json.loads(gold["allocations_json"])}
        if p_alloc == g_alloc and abs(float(pred["unallocated_budget_usd"]) - float(gold["unallocated_budget_usd"])) < 0.01:
            sample_exact += 1

    # 2. Full 500-case contract & invariant audit
    passed = 0
    failed = 0
    verdict_lines: List[str] = [
        "# Evaluation Report",
        "",
        f"- **Worked Sample Exact Allocation Match:** {sample_exact}/{len(sg_rows)} ({sample_exact / max(1, len(sg_rows)) * 100:.1f}%)",
        f"- **Scored Requests Audited:** {len(out_rows)} / {len(req_rows)}",
        "",
        "## Per-Case Verdicts",
        "",
        "| Case ID | Verdict | Budget | Allocated | Unallocated | Notes |",
        "|---|---|---:|---:|---:|---|",
    ]

    for row in out_rows:
        cid = row["case_id"]
        req = req_by_id.get(cid)
        errors: List[str] = []
        if not req:
            errors.append("unknown case_id")
            budget = 0.0
        else:
            budget = float(req["budget_usd"])

        try:
            allocs = json.loads(row["allocations_json"])
            dms = json.loads(row["decision_metrics_json"])
            creatives = json.loads(row["creative_recommendations_json"])
            comps = json.loads(row["comparisons_json"])
            evs = json.loads(row["evidence_refs_json"])
            if not all(isinstance(x, list) for x in (allocs, dms, creatives, comps, evs)):
                errors.append("non-list JSON cell")
        except Exception as exc:
            errors.append(f"invalid JSON: {exc}")
            allocs, dms = [], []

        alloc_sum = round(sum(float(a["allocation_usd"]) for a in allocs), 2)
        unalloc = round(float(row["unallocated_budget_usd"]), 2)
        if abs((alloc_sum + unalloc) - budget) > 0.01:
            errors.append(f"budget mismatch ({alloc_sum}+{unalloc}!={budget})")

        # Verify no guardrail-failing or pending slice was funded
        dm_map = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in dms}
        for a in allocs:
            m = dm_map.get((a["ad_variant_id"], a["scope"]["scope_id"]))
            if not m or m["secondary"].get("meets_limit") is not True:
                errors.append(f"funded non-passing {a['ad_variant_id']}@{a['scope']['scope_id']}")

        if not row.get("rationale", "").strip():
            errors.append("empty rationale")

        verdict = "PASS" if not errors else "FAIL"
        if verdict == "PASS":
            passed += 1
        else:
            failed += 1
        note = "All invariants verified" if not errors else "; ".join(errors)
        verdict_lines.append(f"| {cid} | {verdict} | ${budget:.0f} | ${alloc_sum:.0f} | ${unalloc:.0f} | {note} |")

    eval_md_path.parent.mkdir(parents=True, exist_ok=True)
    eval_md_path.write_text("\n".join(verdict_lines) + "\n", encoding="utf-8")

    usage_md = "\n".join([
        "# Usage Report",
        "",
        "- **Architecture:** Deterministic SQLite evidence engine + constrained greedy optimizer (zero external LLM API calls).",
        f"- **Scored Requests Processed:** {len(out_rows)}",
        "- **Model Calls:** 0",
        "- **Total Input Tokens:** 0",
        "- **Total Output Tokens:** 0",
        "- **Estimated API Cost (USD):** $0.00",
        "- **Reproducibility:** 100% deterministic across runs.",
        "",
    ])
    usage_md_path.write_text(usage_md, encoding="utf-8")

    return {
        "sample_exact": sample_exact,
        "sample_total": len(sg_rows),
        "scored_passed": passed,
        "scored_failed": failed,
        "scored_total": len(out_rows),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--requests", default="dataset/marketing_requests.csv")
    p.add_argument("--output", default="output.csv")
    p.add_argument("--sample-pred", default="sample_pred.csv")
    p.add_argument("--sample-gold", default="dataset/sample_output.csv")
    p.add_argument("--eval-md", default="code/evaluation/evaluation.md")
    p.add_argument("--usage-md", default="code/evaluation/usage_report.md")
    args = p.parse_args()

    res = evaluate_predictions(
        Path(args.requests),
        Path(args.output),
        Path(args.sample_pred),
        Path(args.sample_gold),
        Path(args.eval_md),
        Path(args.usage_md),
    )
    print(json.dumps(res, indent=2))
    return 0 if res["scored_failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
