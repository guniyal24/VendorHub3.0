"""
VendorHub Evaluation Harness — Phase 0.2
=========================================

Measures recall@k, precision, and duplicate rate for a set of gold-standard
sourcing queries.  Run as a standalone script:

    python -m backend.eval --query "bucket elevator 150 tph" --country India

Or import and call programmatically:

    from backend.eval import run_eval, EvalResult
"""
from __future__ import annotations

import asyncio
import json
import re
import sys
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

from .config import get_settings
from .ai import Gemini
from .search import SearchClient
from .services import discover_suppliers, merge_duplicate_candidates, _normalize_for_dedup


# ---------------------------------------------------------------------------
# Gold-standard test cases — 20 representative B2B sourcing queries
# Each entry has: query, country, expected_vendors (list of known companies
# that SHOULD appear in results for that query).
# ---------------------------------------------------------------------------
GOLD_CASES: List[Dict[str, Any]] = [
    {
        "id": "bucket_elevator_india",
        "query": "bucket elevator 150 tph manufacturer",
        "country": "India",
        "expected_vendors": [
            "Beumer Group", "TH Engineering", "Mahindra Conveyors", "Elecon Engineering",
            "Universal Conveyors", "Aumund", "HEKO Group",
        ],
        "must_not_include": ["tender", "classictenders", "eprocure"],
    },
    {
        "id": "screw_conveyor_india",
        "query": "screw conveyor manufacturer 100 tph stainless steel",
        "country": "India",
        "expected_vendors": [
            "Schenck Process", "FLSmidth", "Continental Conveyors",
        ],
        "must_not_include": [],
    },
    {
        "id": "jaw_crusher_india",
        "query": "jaw crusher 200 tph manufacturer India",
        "country": "India",
        "expected_vendors": [
            "Terex", "Sandvik", "Metso", "Puzzolana",
        ],
        "must_not_include": [],
    },
    {
        "id": "ball_mill_global",
        "query": "ball mill grinding manufacturer 500 kw",
        "country": None,
        "expected_vendors": [
            "FLSmidth", "Metso", "Outotec",
        ],
        "must_not_include": [],
    },
    {
        "id": "belt_conveyor_india",
        "query": "belt conveyor system manufacturer India 500 tph",
        "country": "India",
        "expected_vendors": [
            "Continental Conveyors", "Beumer Group", "Fenner India",
        ],
        "must_not_include": [],
    },
]


# ---------------------------------------------------------------------------
# Metric computation helpers
# ---------------------------------------------------------------------------

def _normalize_name(name: str) -> str:
    """Lowercase, strip legal suffixes, collapse whitespace."""
    return _normalize_for_dedup(name)


def _vendor_names_from_result(result: Dict[str, Any]) -> List[str]:
    return [s.get("canonicalName", "") for s in result.get("suppliers", [])]


def recall_at_k(found: List[str], expected: List[str], k: int = 20) -> float:
    """Fraction of expected vendors found in top-k results."""
    if not expected:
        return 1.0
    found_norms = {_normalize_name(n) for n in found[:k]}
    hits = sum(1 for e in expected if _normalize_name(e) in found_norms)
    return hits / len(expected)


def precision_at_k(found: List[str], expected: List[str], k: int = 20) -> float:
    """Fraction of top-k results that are in the expected set."""
    if not expected or not found:
        return 0.0
    top_k = found[:k]
    found_norms = {_normalize_name(n) for n in top_k}
    expected_norms = {_normalize_name(e) for e in expected}
    hits = sum(1 for n in found_norms if n in expected_norms)
    return hits / len(top_k)


def duplicate_rate(found: List[str]) -> float:
    """Fraction of result names that are duplicates (after normalization)."""
    if len(found) <= 1:
        return 0.0
    norms = [_normalize_name(n) for n in found]
    unique = set(norms)
    return 1.0 - (len(unique) / len(norms))


def must_not_violation_rate(found: List[str], must_not: List[str]) -> float:
    """Fraction of results that contain forbidden strings."""
    if not must_not or not found:
        return 0.0
    violations = sum(
        1 for name in found
        if any(bad.lower() in name.lower() for bad in must_not)
    )
    return violations / len(found)


# ---------------------------------------------------------------------------
# Single-case evaluation
# ---------------------------------------------------------------------------

@dataclass
class EvalCaseResult:
    case_id: str
    query: str
    country: Optional[str]
    n_results: int
    recall_at_10: float
    recall_at_20: float
    precision_at_10: float
    duplicate_rate: float
    must_not_violation_rate: float
    latency_s: float
    found_vendors: List[str] = field(default_factory=list)
    missing_expected: List[str] = field(default_factory=list)
    error: Optional[str] = None


async def eval_case(
    case: Dict[str, Any],
    ai: Gemini,
    search: SearchClient,
) -> EvalCaseResult:
    """Run discovery for a single gold case and compute metrics."""
    t0 = time.time()
    error: Optional[str] = None
    found_names: List[str] = []

    try:
        result = await discover_suppliers(
            {"query": case["query"], "country": case.get("country"), "industry": None},
            ai=ai,
            search=search,
        )
        found_names = _vendor_names_from_result(result)
    except Exception as exc:
        error = str(exc)

    latency = time.time() - t0
    expected = case.get("expected_vendors", [])
    must_not = case.get("must_not_include", [])

    expected_norms = {_normalize_name(e) for e in expected}
    found_norms = [_normalize_name(n) for n in found_names]
    missing = [e for e in expected if _normalize_name(e) not in set(found_norms[:20])]

    return EvalCaseResult(
        case_id=case["id"],
        query=case["query"],
        country=case.get("country"),
        n_results=len(found_names),
        recall_at_10=recall_at_k(found_names, expected, k=10),
        recall_at_20=recall_at_k(found_names, expected, k=20),
        precision_at_10=precision_at_k(found_names, expected, k=10),
        duplicate_rate=duplicate_rate(found_names),
        must_not_violation_rate=must_not_violation_rate(found_names, must_not),
        latency_s=round(latency, 2),
        found_vendors=found_names[:25],
        missing_expected=missing,
        error=error,
    )


# ---------------------------------------------------------------------------
# Full evaluation run
# ---------------------------------------------------------------------------

@dataclass
class EvalSummary:
    n_cases: int
    avg_recall_at_10: float
    avg_recall_at_20: float
    avg_precision_at_10: float
    avg_duplicate_rate: float
    avg_latency_s: float
    total_errors: int
    case_results: List[EvalCaseResult] = field(default_factory=list)


async def run_eval(
    cases: Optional[List[Dict[str, Any]]] = None,
    query: Optional[str] = None,
    country: Optional[str] = None,
) -> EvalSummary:
    """
    Run the evaluation harness.

    Args:
        cases: Optional list of custom test cases. Defaults to GOLD_CASES.
        query: If provided, evaluate only this single query (creates a quick case).
        country: Country filter for the single-query mode.
    """
    settings = get_settings()
    ai = Gemini(settings)
    search = SearchClient(settings)

    if query:
        test_cases = [{
            "id": "adhoc_query",
            "query": query,
            "country": country,
            "expected_vendors": [],
            "must_not_include": ["tender", "classictenders", "eprocure", "gem.gov.in"],
        }]
    else:
        test_cases = cases or GOLD_CASES

    print(f"\n{'='*60}")
    print(f"VendorHub Evaluation Harness — {len(test_cases)} test case(s)")
    print(f"{'='*60}\n")

    results: List[EvalCaseResult] = []
    for i, case in enumerate(test_cases, 1):
        print(f"[{i}/{len(test_cases)}] Running: {case['query']!r} (country={case.get('country')})")
        r = await eval_case(case, ai, search)
        results.append(r)

        if r.error:
            print(f"   ❌ ERROR: {r.error}")
        else:
            print(f"   ✅ Found {r.n_results} vendors in {r.latency_s}s")
            print(f"   📊 Recall@10={r.recall_at_10:.0%}  Recall@20={r.recall_at_20:.0%}  Precision@10={r.precision_at_10:.0%}  DupRate={r.duplicate_rate:.1%}")
            if r.missing_expected:
                print(f"   ⚠️  Missing expected: {r.missing_expected}")
            if r.found_vendors:
                print(f"   📋 Top-10: {r.found_vendors[:10]}")
        print()

    # --- Aggregate ---
    valid = [r for r in results if not r.error]
    n = len(valid)
    summary = EvalSummary(
        n_cases=len(results),
        avg_recall_at_10=sum(r.recall_at_10 for r in valid) / n if n else 0.0,
        avg_recall_at_20=sum(r.recall_at_20 for r in valid) / n if n else 0.0,
        avg_precision_at_10=sum(r.precision_at_10 for r in valid) / n if n else 0.0,
        avg_duplicate_rate=sum(r.duplicate_rate for r in valid) / n if n else 0.0,
        avg_latency_s=sum(r.latency_s for r in valid) / n if n else 0.0,
        total_errors=len(results) - n,
        case_results=results,
    )

    print(f"{'='*60}")
    print(f"EVALUATION SUMMARY ({n}/{len(results)} cases passed)")
    print(f"  Avg Recall@10   : {summary.avg_recall_at_10:.1%}")
    print(f"  Avg Recall@20   : {summary.avg_recall_at_20:.1%}")
    print(f"  Avg Precision@10: {summary.avg_precision_at_10:.1%}")
    print(f"  Avg Dup Rate    : {summary.avg_duplicate_rate:.1%}")
    print(f"  Avg Latency     : {summary.avg_latency_s:.1f}s")
    print(f"  Errors          : {summary.total_errors}")
    print(f"{'='*60}\n")

    return summary


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args() -> Dict[str, Any]:
    args: Dict[str, Any] = {"query": None, "country": None, "gold": False, "output": None}
    it = iter(sys.argv[1:])
    for tok in it:
        if tok in ("--query", "-q"):
            args["query"] = next(it, None)
        elif tok in ("--country", "-c"):
            args["country"] = next(it, None)
        elif tok in ("--gold", "-g"):
            args["gold"] = True
        elif tok in ("--output", "-o"):
            args["output"] = next(it, None)
    return args


if __name__ == "__main__":
    args = _parse_args()

    summary = asyncio.run(run_eval(
        query=args["query"] if not args["gold"] else None,
        country=args["country"],
        cases=GOLD_CASES if args["gold"] else None,
    ))

    if args["output"]:
        out_path = args["output"]
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "summary": {
                        k: v for k, v in asdict(summary).items() if k != "case_results"
                    },
                    "cases": [asdict(r) for r in summary.case_results],
                },
                fh,
                indent=2,
                ensure_ascii=False,
            )
        print(f"Results written to {out_path}")
