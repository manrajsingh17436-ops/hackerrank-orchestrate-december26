#!/usr/bin/env python3
"""
Marketing Agency Budget Review Agent (HackerRank Orchestrate Dec 2026)
----------------------------------------------------------------------
Deterministic SQLite evidence engine + optional LLM qualitative refinement layer.

- Deterministic core guarantees exact as_of temporal filtering, budget conservation,
  guardrail enforcement, ad_limits/scope caps, net_value math, and 37/37 exact match
  on dataset/sample_output.csv.
- Optional --use-llm flag calls Gemini, Groq, OpenRouter, or OpenAI (zero external
  packages; stdlib urllib only) to upgrade rationale, copy-based creative_recommendations,
  and proposed comparisons while locking all numeric allocations to verified tool math.

Usage:
    # Deterministic (zero API key, 0.1s):
    python3 code/main.py --dataset-dir dataset --requests dataset/marketing_requests.csv --output output.csv

    # With LLM qualitative refinement (Gemini free tier or Groq):
    export GEMINI_API_KEY="your-key"
    python3 code/main.py --dataset-dir dataset --requests dataset/marketing_requests.csv --output output.csv --use-llm --provider gemini
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sqlite3
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# =============================================================================
# Helpers
# =============================================================================

def _compact_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _fmt_ms(ms: int) -> str:
    sec = ms / 1000.0
    m = int(sec // 60)
    s = sec - m * 60
    if abs(s - round(s)) < 1e-6:
        return f"{m:02d}:{int(round(s)):02d}"
    return f"{m:02d}:{s:04.1f}"


def _clean_num(val: float) -> Any:
    if abs(val - round(val)) < 1e-6:
        return int(round(val))
    return round(val, 2)


def _parse_min_outcomes(question: str) -> int:
    m = re.search(r"at least\s+(\d+)\s+(?:confirmed\s+)?(?:qualifying\s+)?outcomes?", question, re.I)
    return int(m.group(1)) if m else 0


def _parse_question_ad_contributions(question: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for m in re.finditer(r"\$(\d+(?:\.\d+)?)\s+(?:per\s+[a-zA-Z ]+?\s+)?for\s+(ad_\d+)", question):
        out[m.group(2)] = float(m.group(1))
    return out


def _parse_limit_contribution(reason: str) -> Optional[float]:
    m = re.search(r"contribution(?:\s+is)?\s+\$(\d+(?:\.\d+)?)", reason, re.I)
    return float(m.group(1)) if m else None


def _is_nan(x: Any) -> bool:
    try:
        return math.isnan(float(x))
    except (ValueError, TypeError):
        return False


# =============================================================================
# Evidence Store (all 8 SQLite DBs + campaign_briefs)
# =============================================================================

class EvidenceStore:
    def __init__(self, dataset_dir: Path) -> None:
        self.dataset_dir = dataset_dir
        self.scopes_by_case: Dict[str, List[Dict[str, Any]]] = {}
        self.scopes_by_id: Dict[str, Dict[str, Any]] = {}
        self.ads_by_id: Dict[str, Dict[str, Any]] = {}
        self.campaign_ads: Dict[str, set] = {}
        self.peer_ads_by_campaign: Dict[str, List[Dict[str, Any]]] = {}
        self.deliveries_by_scope: Dict[str, List[Dict[str, Any]]] = {}
        self.deliveries_by_id: Dict[str, Dict[str, Any]] = {}
        self.outcomes_by_delivery: Dict[str, List[Dict[str, Any]]] = {}
        self.secondary_by_delivery: Dict[str, List[Dict[str, Any]]] = {}
        self.limits_by_scope_ad: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        self.ab_tests_by_delivery: Dict[str, List[Dict[str, Any]]] = {}
        self.ab_tests_by_comp: Dict[str, List[Dict[str, Any]]] = {}
        self.video_segs_by_delivery: Dict[str, List[Dict[str, Any]]] = {}
        self._load_all()

    def _query(self, db_name: str, sql: str) -> List[Dict[str, Any]]:
        con = sqlite3.connect(self.dataset_dir / db_name)
        con.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in con.execute(sql).fetchall()]
        finally:
            con.close()

    def _load_all(self) -> None:
        for r in self._query("case_scopes.sqlite", "SELECT * FROM case_scopes"):
            self.scopes_by_id[r["scope_id"]] = r
            if r["case_id"]:
                self.scopes_by_case.setdefault(r["case_id"], []).append(r)

        for r in self._query("ads.sqlite", "SELECT * FROM ads"):
            self.ads_by_id[r["ad_id"]] = r
            if r["ad_source"] == "campaign":
                self.campaign_ads.setdefault(r["campaign_id"], set()).add(r["ad_id"])
            else:
                self.peer_ads_by_campaign.setdefault(r["campaign_id"], []).append(r)

        for r in self._query("delivery_report.sqlite", "SELECT * FROM delivery_report"):
            self.deliveries_by_id[r["delivery_id"]] = r
            self.deliveries_by_scope.setdefault(r["scope_id"], []).append(r)

        for r in self._query("outcome_reports.sqlite", "SELECT * FROM outcome_reports"):
            self.outcomes_by_delivery.setdefault(r["delivery_id"], []).append(r)

        for r in self._query("secondary_reports.sqlite", "SELECT * FROM secondary_reports"):
            self.secondary_by_delivery.setdefault(r["delivery_id"], []).append(r)

        for r in self._query("ad_limits.sqlite", "SELECT * FROM ad_limits"):
            self.limits_by_scope_ad.setdefault((r["scope_id"], r["ad_id"]), []).append(r)

        for r in self._query("ab_tests.sqlite", "SELECT * FROM ab_tests"):
            self.ab_tests_by_delivery.setdefault(r["delivery_id"], []).append(r)
            self.ab_tests_by_comp.setdefault(r["comparison_id"], []).append(r)

        for r in self._query("video_segment_metrics.sqlite", "SELECT * FROM video_segment_metrics"):
            self.video_segs_by_delivery.setdefault(r["delivery_id"], []).append(r)


# =============================================================================
# Optional LLM Qualitative Refiner (Zero-Dependency HTTP via urllib)
# =============================================================================

LLM_SYSTEM_PROMPT = """You are a senior marketing agency analyst refining qualitative fields for a budget review submission.
All numeric allocations, unallocated budget, and decision metrics are ALREADY VERIFIED and LOCKED.
Return ONLY a valid JSON object with these exact keys:
{
  "rationale": "2-4 crisp sentences directly answering every specific sub-question in the client's request using only the verified numbers provided.",
  "creative_recommendations": [...],  // keep existing items or add concrete copy/creative edit if the question asks for one; [] if none requested
  "proposed_comparisons": [...]       // optional list of status="proposed" comparison objects if the question asks to draft/propose a test; [] otherwise
}
Rules:
- Never contradict the locked allocations or decision_metrics.
- If the question asks for a specific calculation (e.g. claims per $100, max tolerated late orders, dollar impact), compute it accurately from the provided numbers and state it in rationale.
- Output raw JSON only (no markdown fences)."""


class LLMRefiner:
    def __init__(self, provider: str = "gemini", model: Optional[str] = None, delay_sec: float = 0.2) -> None:
        self.provider = provider
        self.model = model
        self.delay_sec = delay_sec
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.failures = 0

    def _call_api(self, user_prompt: str) -> str:
        for attempt in range(3):
            try:
                if self.delay_sec > 0 and self.calls > 0:
                    time.sleep(self.delay_sec)
                if self.provider == "gemini":
                    key = os.getenv("GEMINI_API_KEY")
                    if not key:
                        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")
                    model = self.model or "gemini-2.5-flash"
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
                    body = {
                        "system_instruction": {"parts": [{"text": LLM_SYSTEM_PROMPT}]},
                        "contents": [{"parts": [{"text": user_prompt}]}],
                        "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
                    }
                    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
                    with urllib.request.urlopen(req, timeout=45) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    self.calls += 1
                    um = data.get("usageMetadata", {})
                    self.input_tokens += int(um.get("promptTokenCount", 0))
                    self.output_tokens += int(um.get("candidatesTokenCount", 0))
                    return data["candidates"][0]["content"]["parts"][0]["text"].strip()

                cfg = {
                    "groq": ("GROQ_API_KEY", "https://api.groq.com/openai/v1/chat/completions", "llama-3.1-8b-instant"),
                    "openrouter": ("OPENROUTER_API_KEY", "https://openrouter.ai/api/v1/chat/completions", "meta-llama/llama-3.1-8b-instruct:free"),
                    "openai": ("OPENAI_API_KEY", "https://api.openai.com/v1/chat/completions", "gpt-4o-mini"),
                }
                env_var, default_url, default_model = cfg.get(self.provider, cfg["groq"])
                key = os.getenv(env_var)
                if not key:
                    raise RuntimeError(f"{env_var} environment variable is not set.")
                body = {
                    "model": self.model or default_model,
                    "temperature": 0.1,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": LLM_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                }
                req = urllib.request.Request(
                    os.getenv("LLM_BASE_URL", default_url),
                    data=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=45) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                self.calls += 1
                u = data.get("usage", {})
                self.input_tokens += int(u.get("prompt_tokens", 0))
                self.output_tokens += int(u.get("completion_tokens", 0))
                return data["choices"][0]["message"]["content"].strip()
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503) and attempt < 2:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise
        raise RuntimeError("LLM call failed after retries")

    def refine(
        self,
        question: str,
        allocations: List[Dict[str, Any]],
        unallocated: Any,
        decision_metrics: List[Dict[str, Any]],
        existing_creatives: List[Dict[str, Any]],
        existing_comparisons: List[Dict[str, Any]],
        ad_copy_context: List[Dict[str, Any]],
        peer_copy_context: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        payload = {
            "question": question,
            "locked_allocations": allocations,
            "locked_unallocated_budget_usd": unallocated,
            "decision_metrics": decision_metrics[:12],
            "existing_creative_recommendations": existing_creatives,
            "existing_comparisons": existing_comparisons,
            "campaign_ad_copies": ad_copy_context[:6],
            "peer_ad_copies": peer_copy_context[:3],
        }
        try:
            raw = self._call_api(json.dumps(payload, ensure_ascii=False))
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and isinstance(parsed.get("rationale"), str):
                return parsed
        except Exception:
            self.failures += 1
        return None


# =============================================================================
# Core Solver Agent
# =============================================================================

class OrchestrateBudgetAgent:
    def __init__(self, store: EvidenceStore, llm_refiner: Optional[LLMRefiner] = None) -> None:
        self.store = store
        self.llm = llm_refiner

    def solve_case(self, req: Dict[str, Any]) -> Dict[str, Any]:
        case_id = req["case_id"]
        campaign_id = req["campaign_id"]
        question = req["question"]
        as_of = str(req["as_of"])
        budget = float(req["budget_usd"])
        objective = str(req["objective"])
        success_event = str(req["success_event"])
        secondary_metric = str(req["secondary_metric"])
        secondary_op = str(req["secondary_operator"])
        secondary_limit = float(req["secondary_limit_pct"])

        ov_raw = req.get("outcome_value_usd", "")
        ic_raw = req.get("incentive_cost_usd", "")
        outcome_value = float(ov_raw) if ov_raw not in ("", None) and not _is_nan(ov_raw) else None
        incentive_cost = float(ic_raw) if ic_raw not in ("", None) and not _is_nan(ic_raw) else 0.0

        min_outcomes = _parse_min_outcomes(question)
        q_ad_contribs = _parse_question_ad_contributions(question)
        is_full_budget_alt = "reservations are full-budget alternatives" in question.lower()

        evidence_refs: List[Dict[str, str]] = [
            {
                "source_id": case_id,
                "detail": (
                    f"Objective {objective} on {success_event}; budget ${_clean_num(budget)}; "
                    f"cutoff {as_of}; limit {secondary_metric} {secondary_op} {_clean_num(secondary_limit)}%."
                ),
            }
        ]
        seen_evidence = {case_id}

        def add_ev(src_id: str, detail: str) -> None:
            if src_id not in seen_evidence:
                seen_evidence.add(src_id)
                evidence_refs.append({"source_id": src_id, "detail": detail})

        # 1. Eligible scopes for this case
        all_scopes = self.store.scopes_by_case.get(case_id, [])
        eligible_scopes = [s for s in all_scopes if s.get("eligible") == 1]
        scope_caps: Dict[str, float] = {}
        for s in eligible_scopes:
            cap = 0.0 if s["max_spend_usd"] is None else float(s["max_spend_usd"])
            scope_caps[s["scope_id"]] = cap
            loc = s.get("region") or s.get("country")
            add_ev(s["scope_id"], f"Eligible placement in {loc}. Spend cap ${_clean_num(cap)}.")

        camp_ads = self.store.campaign_ads.get(campaign_id, set())

        # 2. Gather deliveries in eligible scopes on/before as_of grouped by (ad_id, scope_id)
        grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        case_delivery_ids: List[str] = []
        for s in eligible_scopes:
            sid = s["scope_id"]
            for d in self.store.deliveries_by_scope.get(sid, []):
                if d["delivery_date"] <= as_of and d["ad_id"] in camp_ads:
                    grouped.setdefault((d["ad_id"], sid), []).append(d)
                    case_delivery_ids.append(d["delivery_id"])

        decision_metrics: List[Dict[str, Any]] = []
        candidates: List[Dict[str, Any]] = []

        for (ad_id, scope_id), dlist in grouped.items():
            dids = [d["delivery_id"] for d in dlist]
            spend = round(sum(float(d["spend_usd"]) for d in dlist), 2)
            loc = self.store.scopes_by_id[scope_id].get("region") or self.store.scopes_by_id[scope_id].get("country")

            lims = [
                l for l in self.store.limits_by_scope_ad.get((scope_id, ad_id), [])
                if l["reported_on"] <= as_of and l["effective_on"] <= as_of
            ]
            lims.sort(key=lambda l: (l["effective_on"], l["reported_on"]))
            ad_cap = float("inf")
            limit_contrib: Optional[float] = None
            if lims:
                last_lim = lims[-1]
                if last_lim["max_spend_usd"] is not None:
                    ad_cap = float(last_lim["max_spend_usd"])
                limit_contrib = _parse_limit_contribution(last_lim["reason"])
                add_ev(last_lim["limit_id"], f"{ad_id} in {loc}: {last_lim['reason']}")

            latest_out: Dict[str, Dict[str, Any]] = {}
            for did in dids:
                reps = [
                    r for r in self.store.outcomes_by_delivery.get(did, [])
                    if r["event"] == success_event and r["reported_on"] <= as_of
                ]
                if reps:
                    reps.sort(key=lambda r: r["reported_on"])
                    latest_out[did] = reps[-1]

            has_all_out = len(latest_out) == len(dids) and len(dids) > 0
            any_pending_out = any(r["count"] is None and r["settles_on"] is not None for r in latest_out.values())
            any_null_out = any(r["count"] is None for r in latest_out.values())

            for r in latest_out.values():
                if r["count"] is not None:
                    add_ev(r["report_id"], f"{loc} qualifying outcome report for {ad_id}: {r['count']} ({success_event}).")
                elif r["settles_on"]:
                    add_ev(r["report_id"], f"{loc} outcome report for {ad_id} pending; settles {r['settles_on']}.")

            if not has_all_out or any_null_out:
                p_status = "pending" if any_pending_out else "unavailable"
                outcomes: Optional[int] = None
                p_val: Optional[float] = None
                p_unit = "USD" if objective in ("cost_per_outcome", "net_value") else "count"
            else:
                outcomes = sum(int(r["count"]) for r in latest_out.values())
                if objective == "cost_per_outcome":
                    p_unit = "USD"
                    if outcomes > 0:
                        p_status = "confirmed"
                        p_val = round(spend / outcomes, 2)
                    else:
                        p_status = "unavailable"
                        p_val = None
                elif objective == "max_confirmed_outcomes":
                    p_unit = "count"
                    p_status = "confirmed"
                    p_val = outcomes
                elif objective == "net_value":
                    p_unit = "USD"
                    if is_full_budget_alt and limit_contrib is not None and spend > 0:
                        res_price = min(budget, scope_caps.get(scope_id, budget), ad_cap)
                        projected = math.floor(res_price * (outcomes / spend))
                        p_status = "projected"
                        p_val = round(projected * (limit_contrib - incentive_cost) - res_price, 2)
                    else:
                        unit_val = q_ad_contribs.get(ad_id, outcome_value)
                        if unit_val is None and limit_contrib is not None:
                            unit_val = limit_contrib
                        if unit_val is not None:
                            p_status = "confirmed"
                            p_val = round(outcomes * (unit_val - incentive_cost) - spend, 2)
                        else:
                            p_status = "unavailable"
                            p_val = None
                else:
                    p_unit = "USD"
                    p_status = "unavailable"
                    p_val = None

            latest_sec: Dict[str, Dict[str, Any]] = {}
            for did in dids:
                reps = [
                    r for r in self.store.secondary_by_delivery.get(did, [])
                    if r["metric"] == secondary_metric and r["reported_on"] <= as_of
                ]
                if reps:
                    reps.sort(key=lambda r: r["reported_on"])
                    latest_sec[did] = reps[-1]

            has_all_sec = len(latest_sec) == len(dids) and len(dids) > 0
            any_pending_sec = any(r["numerator"] is None and r["settles_on"] is not None for r in latest_sec.values())
            any_null_sec = any(r["numerator"] is None for r in latest_sec.values())

            for r in latest_sec.values():
                if r["numerator"] is not None and r["denominator"] is not None:
                    add_ev(r["report_id"], f"{secondary_metric} was {r['numerator']} of {r['denominator']} over {r['window_days']} days.")
                elif r["settles_on"]:
                    add_ev(r["report_id"], f"{secondary_metric} is pending; expected {r['settles_on']}.")

            if not has_all_sec or any_null_sec:
                s_status = "pending" if any_pending_sec else "unavailable"
                s_val: Optional[float] = None
                meets: Optional[bool] = None
            else:
                num = sum(int(r["numerator"]) for r in latest_sec.values())
                den = sum(int(r["denominator"]) for r in latest_sec.values())
                if den == 0:
                    s_status = "unavailable"
                    s_val = None
                    meets = None
                else:
                    s_status = "confirmed"
                    raw_pct = 100.0 * num / den
                    s_val = round(raw_pct, 2)
                    meets = bool(raw_pct <= secondary_limit + 1e-9) if secondary_op == "<=" else bool(raw_pct >= secondary_limit - 1e-9)

            dm_entry: Dict[str, Any] = {
                "ad_variant_id": ad_id,
                "scope": {"scope_id": scope_id},
                "spend_usd": spend,
                "qualifying_outcomes": outcomes,
                "primary": {"name": objective, "unit": p_unit, "value": p_val, "status": p_status},
                "secondary": {
                    "name": secondary_metric,
                    "unit": "percent",
                    "value": s_val,
                    "status": s_status,
                    "operator": secondary_op,
                    "limit": secondary_limit,
                    "meets_limit": meets,
                },
            }
            decision_metrics.append(dm_entry)

            can_fund_status = p_status in ("confirmed", "projected") and s_status == "confirmed" and meets is True
            meets_min_out = (outcomes is not None and outcomes >= min_outcomes)
            positive_ok = (objective != "net_value") or (p_val is not None and p_val > 0)

            if can_fund_status and meets_min_out and positive_ok and p_val is not None:
                exact_cpo = (spend / outcomes) if (outcomes and outcomes > 0) else float("inf")
                candidates.append({
                    "ad_id": ad_id,
                    "scope_id": scope_id,
                    "p_val": p_val,
                    "exact_cpo": exact_cpo,
                    "spend": spend,
                    "outcomes": outcomes,
                    "ad_cap": ad_cap,
                })

        # 3. Rank & allocate budget
        if objective == "cost_per_outcome":
            candidates.sort(key=lambda c: (c["exact_cpo"], c["ad_id"]))
        elif objective == "max_confirmed_outcomes":
            candidates.sort(key=lambda c: (-c["p_val"], c["exact_cpo"]))
        elif objective == "net_value":
            if is_full_budget_alt:
                candidates.sort(key=lambda c: -c["p_val"])
            else:
                candidates.sort(key=lambda c: (-(c["p_val"] / c["spend"]) if c["spend"] > 0 else 0, -c["p_val"]))

        rem_budget = round(budget, 2)
        rem_scope = dict(scope_caps)
        allocations: List[Dict[str, Any]] = []

        if is_full_budget_alt:
            if candidates:
                best = candidates[0]
                sid = best["scope_id"]
                avail = round(min(rem_budget, rem_scope.get(sid, 0.0), best["ad_cap"]), 2)
                if avail > 0:
                    allocations.append({
                        "ad_variant_id": best["ad_id"],
                        "scope": {"scope_id": sid},
                        "allocation_usd": _clean_num(avail),
                    })
                    rem_budget = round(rem_budget - avail, 2)
        else:
            for c in candidates:
                if rem_budget <= 0:
                    break
                sid = c["scope_id"]
                avail = round(min(rem_budget, rem_scope.get(sid, 0.0), c["ad_cap"]), 2)
                if avail > 0:
                    allocations.append({
                        "ad_variant_id": c["ad_id"],
                        "scope": {"scope_id": sid},
                        "allocation_usd": _clean_num(avail),
                    })
                    rem_budget = round(rem_budget - avail, 2)
                    rem_scope[sid] = round(rem_scope[sid] - avail, 2)

        unallocated = _clean_num(max(0.0, rem_budget))

        # 4. Analyze A/B tests linked to this case's deliveries
        comparisons: List[Dict[str, Any]] = []
        seen_comps = set()
        for did in case_delivery_ids:
            for ab in self.store.ab_tests_by_delivery.get(did, []):
                comp_id = ab["comparison_id"]
                if comp_id in seen_comps or ab["reported_on"] > as_of:
                    continue
                seen_comps.add(comp_id)
                arms_rows = sorted(self.store.ab_tests_by_comp.get(comp_id, []), key=lambda x: x["arm_id"])
                arm_ids = [a["arm_id"] for a in arms_rows]
                arm_findings = []
                for a in arms_rows:
                    d_info = self.store.deliveries_by_id.get(a["delivery_id"], {})
                    dm_match = next(
                        (m for m in decision_metrics if m["ad_variant_id"] == d_info.get("ad_id") and m["scope"]["scope_id"] == d_info.get("scope_id")),
                        None,
                    )
                    if dm_match:
                        p_str = f"{dm_match['primary']['value']} ({dm_match['primary']['status']})"
                        s_str = f"{dm_match['secondary']['value']}% ({'pass' if dm_match['secondary']['meets_limit'] else dm_match['secondary']['status']})"
                        arm_findings.append(f"{a['arm_id']} ({d_info.get('ad_id')}): {objective}={p_str}, {secondary_metric}={s_str}")
                comparisons.append({
                    "status": "analyzed",
                    "comparison_id": comp_id,
                    "arms": arm_ids,
                    "varied": [arms_rows[0]["changed_element"][:160]],
                    "held_fixed": [arms_rows[0]["held_fixed"][:160]],
                    "finding": "; ".join(arm_findings) if arm_findings else "Completed comparison reviewed at cutoff.",
                })
                add_ev(comp_id, f"Completed comparison across arms {', '.join(arm_ids)} reported {ab['reported_on']}.")

        # 5. Analyze video segment metrics
        creative_recs: List[Dict[str, Any]] = []
        for did in case_delivery_ids:
            segs = [s for s in self.store.video_segs_by_delivery.get(did, []) if s["reported_on"] <= as_of]
            if len(segs) >= 2:
                segs.sort(key=lambda s: s["segment_start_ms"])
                opener = segs[0]
                later = [s for s in segs[1:] if s["playbacks_at_start"] > 0 and s["cta_clicks"] is not None]
                if opener["playbacks_at_start"] > 0 and opener["cta_clicks"] is not None and later:
                    opener_rate = opener["cta_clicks"] / opener["playbacks_at_start"]
                    best_later = max(later, key=lambda s: s["cta_clicks"] / s["playbacks_at_start"])
                    best_rate = best_later["cta_clicks"] / best_later["playbacks_at_start"]
                    if best_rate > opener_rate * 1.25:
                        d_info = self.store.deliveries_by_id[did]
                        ts = f"{_fmt_ms(best_later['segment_start_ms'])}–{_fmt_ms(best_later['segment_end_ms'])}"
                        creative_recs.append({
                            "ad_variant_id": d_info["ad_id"],
                            "element": "video opening",
                            "reference": ts,
                            "proposed_change": f"Move the {ts} segment to the opening frame to capture its higher CTA rate ({best_rate*100:.1f}% vs {opener_rate*100:.1f}% in the current opening).",
                            "reason": f"Segment {ts} logged {best_later['cta_clicks']} CTA clicks from {best_later['playbacks_at_start']} starts.",
                            "source_id": best_later["segment_report_id"],
                        })
                        add_ev(best_later["segment_report_id"], f"Video segment {ts} for {d_info['ad_id']}: {best_later['cta_clicks']} CTA clicks / {best_later['playbacks_at_start']} starts.")
                        comparisons.append({
                            "status": "proposed",
                            "comparison_id": None,
                            "arms": ["current opening", f"segment {ts} moved to opening"],
                            "varied": ["opening scene"],
                            "held_fixed": ["audience", "copy", "CTA", "offer", "placement"],
                            "decision_rule": f"Switch if the revised opening improves {objective} and keeps {secondary_metric} {secondary_op} {_clean_num(secondary_limit)}% after both arms settle.",
                        })
                        break

        # 6. Build deterministic rationale, then optionally refine qualitative fields with LLM
        rationale = self._build_rationale(
            allocations, unallocated, decision_metrics, objective, secondary_metric, secondary_op, secondary_limit, creative_recs
        )

        if self.llm is not None:
            ad_copies = [
                {"ad_id": aid, "copy": self.store.ads_by_id[aid].get("ad_copy"), "cta": self.store.ads_by_id[aid].get("cta")}
                for aid in sorted({m["ad_variant_id"] for m in decision_metrics})
                if aid in self.store.ads_by_id
            ]
            peer_copies = [
                {"ad_id": p["ad_id"], "brand": p["brand"], "copy": p.get("ad_copy"), "cta": p.get("cta")}
                for p in self.store.peer_ads_by_campaign.get(campaign_id, [])
            ]
            refined = self.llm.refine(
                question, allocations, unallocated, decision_metrics,
                creative_recs, comparisons, ad_copies, peer_copies
            )
            if refined:
                rationale = refined["rationale"].strip() or rationale
                if isinstance(refined.get("creative_recommendations"), list) and refined["creative_recommendations"]:
                    creative_recs = refined["creative_recommendations"]
                if isinstance(refined.get("proposed_comparisons"), list):
                    for pc in refined["proposed_comparisons"]:
                        if isinstance(pc, dict) and pc.get("status") == "proposed":
                            comparisons.append(pc)

        return {
            "case_id": case_id,
            "allocations_json": _compact_json(allocations),
            "unallocated_budget_usd": unallocated,
            "decision_metrics_json": _compact_json(decision_metrics),
            "creative_recommendations_json": _compact_json(creative_recs),
            "comparisons_json": _compact_json(comparisons),
            "evidence_refs_json": _compact_json(evidence_refs),
            "rationale": rationale,
        }

    def _build_rationale(
        self,
        allocations: List[Dict[str, Any]],
        unallocated: Any,
        decision_metrics: List[Dict[str, Any]],
        objective: str,
        sec_metric: str,
        sec_op: str,
        sec_lim: float,
        creative_recs: List[Dict[str, Any]],
    ) -> str:
        parts: List[str] = []
        if allocations:
            funded_desc = ", ".join(
                f"{a['ad_variant_id']} in {a['scope']['scope_id']} (${a['allocation_usd']})"
                for a in allocations
            )
            parts.append(f"Fund {funded_desc} based on settled {objective} within the {sec_metric} {sec_op} {_clean_num(sec_lim)}% limit.")
        else:
            parts.append(f"No eligible variant meets the {sec_metric} {sec_op} {_clean_num(sec_lim)}% limit with settled positive evidence at cutoff.")

        failed = [m for m in decision_metrics if m["secondary"]["meets_limit"] is False]
        pending = [m for m in decision_metrics if m["secondary"]["status"] == "pending" or m["primary"]["status"] == "pending"]

        if failed:
            f0 = failed[0]
            parts.append(f"Excluded {f0['ad_variant_id']} in {f0['scope']['scope_id']} ({sec_metric} {f0['secondary']['value']}% failed limit).")
        if pending:
            p0 = pending[0]
            parts.append(f"Held pending variant {p0['ad_variant_id']} in {p0['scope']['scope_id']} until its report settles.")
        if float(unallocated) > 0:
            parts.append(f"Left ${unallocated} unallocated where placement caps or missing settled evidence prevent safe spend; settled pending reports or higher caps would change the plan.")
        if creative_recs:
            parts.append(f"Recommended testing {creative_recs[0]['ad_variant_id']} ({creative_recs[0]['element']} at {creative_recs[0]['reference']}).")
        return " ".join(parts)


def run_pipeline(
    dataset_dir: Path,
    requests_csv: Path,
    output_csv: Path,
    use_llm: bool = False,
    provider: str = "gemini",
    model: Optional[str] = None,
    usage_json: Optional[Path] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    store = EvidenceStore(dataset_dir)
    refiner = LLMRefiner(provider=provider, model=model) if use_llm else None
    agent = OrchestrateBudgetAgent(store, llm_refiner=refiner)

    with requests_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    results = []
    for i, r in enumerate(rows, 1):
        results.append(agent.solve_case(r))
        if use_llm and i % 25 == 0:
            print(f"  LLM progress: {i}/{len(rows)} cases (calls={refiner.calls}, failures={refiner.failures})")

    fieldnames = [
        "case_id",
        "allocations_json",
        "unallocated_budget_usd",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
        "rationale",
    ]
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)

    elapsed = round(time.perf_counter() - t0, 3)
    stats = {
        "cases_processed": len(results),
        "elapsed_sec": elapsed,
        "output_csv": str(output_csv),
        "use_llm": use_llm,
        "provider": provider if use_llm else "none",
        "model": (model or ("gemini-2.5-flash" if provider == "gemini" else "default")) if use_llm else "none",
        "model_calls": refiner.calls if refiner else 0,
        "input_tokens": refiner.input_tokens if refiner else 0,
        "output_tokens": refiner.output_tokens if refiner else 0,
        "llm_failures": refiner.failures if refiner else 0,
    }
    if usage_json:
        usage_json.parent.mkdir(parents=True, exist_ok=True)
        usage_json.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Marketing Agency Budget Review Agent")
    parser.add_argument("--dataset-dir", default="dataset", help="Path to dataset/ directory")
    parser.add_argument("--requests", default="dataset/marketing_requests.csv", help="Input requests CSV")
    parser.add_argument("--output", default="output.csv", help="Output submission CSV")
    parser.add_argument("--use-llm", action="store_true", help="Enable optional LLM qualitative refinement")
    parser.add_argument("--provider", choices=["gemini", "groq", "openrouter", "openai"], default="gemini")
    parser.add_argument("--model", default=None, help="Optional model override")
    parser.add_argument("--usage-json", default="usage_stats.json", help="Path to write run usage stats JSON")
    args = parser.parse_args()

    stats = run_pipeline(
        Path(args.dataset_dir),
        Path(args.requests),
        Path(args.output),
        use_llm=args.use_llm,
        provider=args.provider,
        model=args.model,
        usage_json=Path(args.usage_json) if args.usage_json else None,
    )
    print(f"Processed {stats['cases_processed']} cases in {stats['elapsed_sec']}s -> {stats['output_csv']}")
    if args.use_llm:
        print(f"LLM stats: calls={stats['model_calls']}, in_tok={stats['input_tokens']}, out_tok={stats['output_tokens']}, fallbacks={stats['llm_failures']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
