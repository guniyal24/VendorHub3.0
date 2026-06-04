#!/usr/bin/env python3
"""
Smart Search Algorithm Test Suite
==================================

Tests the 4 pillars of the advanced search algorithm:
1. Intent Extraction   - deterministic + LLM merge
2. Structured Filtering - domain/capacity/industry/negative filters
3. Weighted Ranking    - composite relevance scoring
4. Semantic Matching   - TF-IDF token overlap

Also includes an end-to-end integration test that calls the real APIs.
"""

import asyncio
import json
import os
import sys

# Ensure the backend package is importable
sys.path.insert(0, os.path.dirname(__file__))

from backend.relevance import (
    StructuredIntent,
    extract_intent_deterministic,
    gate_candidates,
    merge_llm_intent,
    rank_results,
    score_candidate_relevance,
    select_top_results_for_extraction,
    structural_filter,
    _extract_capacity_from_text,
    _units_compatible,
    is_hard_blocked,
    is_tender_url,
    is_job_url,
)


PASS = 0
FAIL = 0


def check(name: str, condition: bool, detail: str = ""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name}  {detail}")


# =========================================================================
# TEST 1: Intent Extraction
# =========================================================================
def test_intent_extraction():
    print("\n=== TEST 1: Intent Extraction ===")

    # Test A: Bucket elevator 150 TPH mineral industry
    intent = extract_intent_deterministic(
        "bucket elevator 150 tph for mineral industry",
        country="India",
        industry=None,
    )
    check("capacity_value = 150", intent.capacity_value == 150.0, f"got {intent.capacity_value}")
    check("capacity_unit = tph", intent.capacity_unit == "tph", f"got {intent.capacity_unit}")
    check("capacity_raw detected", intent.capacity_raw is not None)
    check("industry_primary = mineral", intent.industry_primary == "mineral", f"got {intent.industry_primary}")
    check("is_heavy_equipment = True", intent.is_heavy_equipment is True)
    check("exclude_industries has agro terms", any("agro" in x for x in intent.exclude_industries), f"got {intent.exclude_industries}")
    check("industry_family has mining", any("mining" in x for x in intent.industry_family), f"got {intent.industry_family}")
    check("product_synonyms has bucket elevator", any("bucket elevator" in x for x in intent.product_synonyms), f"got {intent.product_synonyms}")
    check("capacity_min = ~60", intent.capacity_min is not None and 55 <= intent.capacity_min <= 65, f"got {intent.capacity_min}")
    check("capacity_max = ~450", intent.capacity_max is not None and 400 <= intent.capacity_max <= 500, f"got {intent.capacity_max}")

    # Test B: Vibrating screen 500 tph for metal industry
    intent2 = extract_intent_deterministic("vibrating screen 500 tph metal industry")
    check("B: capacity = 500", intent2.capacity_value == 500.0)
    check("B: industry = metal", intent2.industry_primary == "metal", f"got {intent2.industry_primary}")
    check("B: heavy = True", intent2.is_heavy_equipment is True)

    # Test C: Rice mill 5 tph (food/agro)
    intent3 = extract_intent_deterministic("rice mill 5 tph", industry="food")
    check("C: capacity = 5", intent3.capacity_value == 5.0)
    check("C: industry = food", intent3.industry_primary == "food", f"got {intent3.industry_primary}")

    # Test D: No capacity specified
    intent4 = extract_intent_deterministic("industrial valve manufacturer")
    check("D: capacity_value is None", intent4.capacity_value is None)
    check("D: product_terms non-empty", len(intent4.product_terms) > 0)

    # Test E: Query with multiple capacity-like numbers
    intent5 = extract_intent_deterministic("ball mill 200 tph for cement industry")
    check("E: capacity = 200", intent5.capacity_value == 200.0)


# =========================================================================
# TEST 2: Structured Filtering
# =========================================================================
def test_structured_filtering():
    print("\n=== TEST 2: Structured Filtering ===")

    intent = extract_intent_deterministic("bucket elevator 150 tph for mineral industry", country="India")

    # Fake search results
    results = [
        # GOOD: Relevant manufacturer
        {"url": "https://www.abc-conveyors.com/bucket-elevator", "title": "Bucket Elevator 150 TPH - ABC Conveyors", "snippet": "We manufacture bucket elevators from 50 to 500 TPH for mining and mineral processing", "domain": "abc-conveyors.com", "query": "bucket elevator 150 tph", "position": 1},
        # BAD: Tender site
        {"url": "https://www.classictenders.com/tenders/bucket-elevator", "title": "Tender for Bucket Elevator", "snippet": "Government tender for bucket elevator procurement", "domain": "classictenders.com", "query": "bucket elevator 150 tph", "position": 2},
        # BAD: Too small capacity
        {"url": "https://www.smallco.com/elevator", "title": "Bucket Elevator 5 TPH - SmallCo", "snippet": "We make bucket elevators up to 5 TPH for small scale agro processing", "domain": "smallco.com", "query": "bucket elevator", "position": 3},
        # BAD: Job listing
        {"url": "https://www.naukri.com/jobs/engineer", "title": "Bucket Elevator Design Engineer Jobs", "snippet": "Apply for bucket elevator engineer position", "domain": "naukri.com", "query": "bucket elevator", "position": 4},
        # BAD: Wikipedia
        {"url": "https://en.wikipedia.org/wiki/Bucket_elevator", "title": "Bucket elevator - Wikipedia", "snippet": "A bucket elevator is a mechanism for hauling flowable bulk materials...", "domain": "en.wikipedia.org", "query": "bucket elevator", "position": 5},
        # GOOD: IndiaMart listing with relevant capacity
        {"url": "https://www.indiamart.com/proddetail/bucket-elevator-150tph.html", "title": "Bucket Elevator 150 TPH - XYZ Industries", "snippet": "XYZ Industries offers bucket elevator capacity 100-200 TPH for mineral industry", "domain": "indiamart.com", "query": "bucket elevator 150 tph indiamart", "position": 6},
        # BAD: Wrong industry (agro)
        {"url": "https://www.agrofarms.com/elevator", "title": "Bucket Elevator for Agriculture - AgroFarms", "snippet": "Bucket elevator for seed and grain processing agriculture farming 2 TPH", "domain": "agrofarms.com", "query": "bucket elevator", "position": 7},
        # BAD: News article
        {"url": "https://www.medium.com/bucket-elevator-guide", "title": "Complete Guide to Bucket Elevators", "snippet": "Learn everything about bucket elevators in this comprehensive guide", "domain": "medium.com", "query": "bucket elevator", "position": 8},
        # GOOD: Another relevant manufacturer
        {"url": "https://www.heavyequip.com/products", "title": "Heavy Equipment - Bucket Elevators for Mining", "snippet": "We supply 50 to 300 TPH bucket elevators for mineral processing plants worldwide", "domain": "heavyequip.com", "query": "bucket elevator mining", "position": 9},
    ]

    filtered = structural_filter(results, intent)
    urls = {r["url"] for r in filtered}

    check("tender site removed", "https://www.classictenders.com/tenders/bucket-elevator" not in urls)
    check("job site removed", "https://www.naukri.com/jobs/engineer" not in urls)
    check("wikipedia removed", "https://en.wikipedia.org/wiki/Bucket_elevator" not in urls)
    check("medium removed", "https://www.medium.com/bucket-elevator-guide" not in urls)
    check("good manufacturer kept", "https://www.abc-conveyors.com/bucket-elevator" in urls)
    check("indiamart kept", "https://www.indiamart.com/proddetail/bucket-elevator-150tph.html" in urls)
    check("heavy equip kept", "https://www.heavyequip.com/products" in urls)

    # Check penalty flags on surviving results
    for r in filtered:
        if r["url"] == "https://www.smallco.com/elevator":
            check("small capacity gets penalty", r.get("_filter_flags", {}).get("capacity_penalty", 0) > 0, f"flags: {r.get('_filter_flags')}")
        if r["url"] == "https://www.agrofarms.com/elevator":
            flags = r.get("_filter_flags", {})
            total = flags.get("capacity_penalty", 0) + flags.get("industry_penalty", 0) + flags.get("negative_penalty", 0)
            check("agro farm gets high penalty", total > 0.3, f"total penalty: {total}, flags: {flags}")

    check(f"filtered from 9 to {len(filtered)}", len(filtered) < 9, f"kept {len(filtered)} / 9")


# =========================================================================
# TEST 3: Weighted Ranking
# =========================================================================
def test_weighted_ranking():
    print("\n=== TEST 3: Weighted Ranking ===")

    intent = extract_intent_deterministic("bucket elevator 150 tph for mineral industry", country="India")

    results = [
        # High relevance: exact product + exact capacity + right industry
        {"url": "https://www.mining-equip.com/bucket-elevator-150tph", "title": "Bucket Elevator 150 TPH for Mining", "snippet": "Premium bucket elevator systems for mineral processing, 150 TPH capacity, ISO certified manufacturer", "domain": "mining-equip.com", "query": "bucket elevator 150 tph", "position": 1, "_filter_flags": {"capacity_penalty": 0, "industry_penalty": 0, "negative_penalty": 0}},
        # Medium relevance: right product, no capacity mentioned
        {"url": "https://www.genericco.com/elevators", "title": "Bucket Elevators - GenericCo", "snippet": "We manufacture various types of bucket elevators for industrial applications", "domain": "genericco.com", "query": "bucket elevator manufacturer", "position": 5, "_filter_flags": {"capacity_penalty": 0, "industry_penalty": 0, "negative_penalty": 0}},
        # Low relevance: wrong product entirely
        {"url": "https://www.pumps.com/products", "title": "Industrial Pumps and Valves", "snippet": "Leading manufacturer of industrial pumps, valves, and fittings", "domain": "pumps.com", "query": "bucket elevator manufacturer", "position": 20, "_filter_flags": {"capacity_penalty": 0, "industry_penalty": 0, "negative_penalty": 0}},
        # Medium-high: IndiaMart page with capacity match
        {"url": "https://www.indiamart.com/proddetail/bucket-elevator.html", "title": "Bucket Elevator 100-200 TPH", "snippet": "Offering bucket elevator with capacity 100 to 200 TPH for mining and mineral processing sector", "domain": "indiamart.com", "query": "bucket elevator 150 tph site:indiamart.com", "position": 3, "_filter_flags": {"capacity_penalty": 0, "industry_penalty": 0, "negative_penalty": 0}},
    ]

    ranked = rank_results(results, intent)

    # The mining-equip result should rank highest
    check("mining-equip ranks first", ranked[0]["domain"] == "mining-equip.com", f"first: {ranked[0]['domain']}")
    # Pumps should rank last
    check("pumps ranks last", ranked[-1]["domain"] == "pumps.com", f"last: {ranked[-1]['domain']}")

    # Check score gradient
    scores = [r.get("_relevance_score", 0) for r in ranked]
    check("scores are descending", all(scores[i] >= scores[i+1] for i in range(len(scores)-1)), f"scores: {scores}")
    check("top score > 0.5", scores[0] > 0.5, f"top score: {scores[0]}")
    check("bottom score < top score", scores[-1] < scores[0], f"bottom: {scores[-1]}, top: {scores[0]}")

    print(f"\n  Score breakdown:")
    for r in ranked:
        print(f"    {r['domain']:30s}  score={r.get('_relevance_score', 0):.4f}")


# =========================================================================
# TEST 4: Semantic Matching (via candidate gating)
# =========================================================================
def test_semantic_matching():
    print("\n=== TEST 4: Semantic Matching + Candidate Gating ===")

    intent = extract_intent_deterministic("bucket elevator 150 tph for mineral industry", country="India")

    candidates = [
        # GOOD: Exact match
        {"canonicalName": "ABC Mining Equipment Pvt Ltd", "description": "Manufacturer of bucket elevators with capacity from 50 to 500 TPH for mineral processing and mining industry", "productFit": "Offers 150 TPH bucket elevators for mining", "confidence": 85},
        # GOOD: Reasonable match
        {"canonicalName": "XYZ Conveyors Ltd", "description": "Industrial conveyor systems including bucket elevators for cement and mineral plants", "productFit": "Bucket elevator manufacturer, various capacities", "confidence": 70},
        # BAD: Wrong product entirely
        {"canonicalName": "PureWater Solutions", "description": "Water treatment and purification systems for residential and commercial use", "productFit": "Not relevant - water treatment company", "confidence": 40},
        # BAD: Too small capacity
        {"canonicalName": "MicroFeed Equipments", "description": "Small scale bucket elevator 2 TPH 5 TPH for agriculture feed processing", "productFit": "Only 2-5 TPH capacity, agriculture sector", "confidence": 45},
        # BAD: Agro sector
        {"canonicalName": "Agro Farm Machines", "description": "Agriculture equipment including bucket elevator for seed and grain processing farming 3 tph", "productFit": "Agriculture sector only, 3 TPH capacity", "confidence": 50},
        # GOOD: Related equipment
        {"canonicalName": "Heavy Duty Systems", "description": "Bucket elevator and conveyor systems 100-300 TPH for metallurgical and mineral processing", "productFit": "150 TPH bucket elevator for mining available", "confidence": 75},
    ]

    gated = gate_candidates(candidates, intent, min_score=25)
    names = [c["canonicalName"] for c in gated]

    check("ABC Mining kept", "ABC Mining Equipment Pvt Ltd" in names)
    check("XYZ Conveyors kept", "XYZ Conveyors Ltd" in names)
    check("Heavy Duty Systems kept", "Heavy Duty Systems" in names)
    check("PureWater filtered out", "PureWater Solutions" not in names, f"remaining: {names}")
    check("MicroFeed filtered or penalized",
          "MicroFeed Equipments" not in names or any(c["canonicalName"] == "MicroFeed Equipments" and c.get("confidence", 0) < 40 for c in gated),
          f"remaining: {names}")

    # Check ordering: ABC should rank highest
    if gated:
        check("ABC has highest confidence", gated[0]["canonicalName"] == "ABC Mining Equipment Pvt Ltd", f"first: {gated[0]['canonicalName']}")

    print(f"\n  Gated candidates ({len(gated)} / {len(candidates)}):")
    for c in gated:
        print(f"    {c['canonicalName']:40s}  conf={c.get('confidence', 0):3d}  issue={c.get('relevanceIssue', '')[:50]}")


# =========================================================================
# TEST 5: Capacity parsing edge cases
# =========================================================================
def test_capacity_parsing():
    print("\n=== TEST 5: Capacity Parsing Edge Cases ===")

    caps = _extract_capacity_from_text("bucket elevator 150 tph heavy duty")
    check("150 tph parsed", len(caps) > 0 and caps[0][0] == 150.0)

    caps2 = _extract_capacity_from_text("5 TPH mini bucket elevator for 2 tph usage")
    check("multiple caps: found 2", len(caps2) >= 2, f"found {len(caps2)}")

    caps3 = _extract_capacity_from_text("capacity ranges from 100 to 500 tph")
    check("range detected", len(caps3) >= 1)

    caps4 = _extract_capacity_from_text("no capacity info here at all")
    check("no caps returns empty", len(caps4) == 0)

    check("tph and t/h compatible", _units_compatible("tph", "t/h"))
    check("tph and kg/h NOT compatible", not _units_compatible("tph", "kg/h"))
    check("mm and cm compatible (both length)", _units_compatible("mm", "cm"))
    check("tph and mtph compatible", _units_compatible("tph", "mtph"))


# =========================================================================
# TEST 6: Domain blocking
# =========================================================================
def test_domain_blocking():
    print("\n=== TEST 6: Domain Blocking ===")

    check("classictenders blocked", is_hard_blocked("classictenders.com"))
    check("wikipedia blocked", is_hard_blocked("wikipedia.org"))
    check("en.wikipedia.org blocked", is_hard_blocked("en.wikipedia.org"))
    check("facebook blocked", is_hard_blocked("facebook.com"))
    check("medium blocked", is_hard_blocked("medium.com"))
    check("naukri blocked", is_hard_blocked("naukri.com"))
    check("indiamart NOT blocked", not is_hard_blocked("indiamart.com"))
    check("alibaba NOT blocked", not is_hard_blocked("alibaba.com"))
    check("custom-domain NOT blocked", not is_hard_blocked("custom-conveyors.com"))

    check("tender URL detected", is_tender_url("https://tendersinfo.com/tenders/123", "tendersinfo.com"))
    check("non-tender URL OK", not is_tender_url("https://abc-conveyors.com/products", "abc-conveyors.com"))
    check("job URL detected", is_job_url("https://naukri.com/jobs/engineer", "naukri.com"))


# =========================================================================
# TEST 7: Top-result selection
# =========================================================================
def test_top_selection():
    print("\n=== TEST 7: Top Result Selection ===")

    results = [{"_relevance_score": 0.9 - i * 0.01, "url": f"https://example.com/{i}"} for i in range(300)]

    top = select_top_results_for_extraction(results, max_to_extract=200)
    check("capped at 200", len(top) == 200)
    check("highest score first", top[0]["_relevance_score"] == 0.9)

    small = [{"_relevance_score": 0.5, "url": f"https://example.com/{i}"} for i in range(50)]
    top2 = select_top_results_for_extraction(small, max_to_extract=200)
    check("small list kept as-is", len(top2) == 50)


# =========================================================================
# TEST 8: End-to-end integration (requires .env with API keys)
# =========================================================================
async def test_e2e_integration():
    print("\n=== TEST 8: End-to-End Integration (Live API) ===")

    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    from backend.config import get_settings
    settings = get_settings()

    if not settings.gemini_api_key or not settings.serper_api_key:
        print("  [SKIP] GEMINI_API_KEY and SERPER_API_KEY required for E2E test")
        return

    from backend.ai import Gemini
    from backend.search import SearchClient
    from backend.services import discover_suppliers

    ai = Gemini(settings)
    search_client = SearchClient(settings)

    query = "bucket elevator 150 tph for mineral industry"
    print(f"\n  Query: '{query}'")
    print("  Running full discovery pipeline (this may take 30-60s)...\n")

    updates = []
    async def on_update(data):
        stage = data.get("stage", "")
        progress = data.get("progress", 0)
        print(f"    [{progress:3d}%] {stage}")
        updates.append(data)

    result = await discover_suppliers(
        {"query": query, "country": "India", "industry": "mineral"},
        ai, search_client, on_update
    )

    plan = result["queryPlan"]
    suppliers = result["suppliers"]
    total_found = result["totalFound"]

    print(f"\n  --- Results ---")
    print(f"  Total search results: {total_found}")
    print(f"  Filtered results: {plan.get('filteredSearchResults', '?')}")
    print(f"  Top ranked results: {plan.get('topRankedResults', '?')}")
    print(f"  Final suppliers: {len(suppliers)}")
    print(f"  Capacity spec: {plan.get('capacitySpec', '?')}")
    print(f"  Industry expansion: {plan.get('industryExpansion', [])}")
    print(f"  Excluded industries: {plan.get('excludeIndustries', [])}")

    check("got suppliers", len(suppliers) > 0, f"found {len(suppliers)}")
    check("total search results > 0", total_found > 0, f"total: {total_found}")
    check("plan has algorithmVersion", plan.get("algorithmVersion") == "v2-smart", f"got: {plan.get('algorithmVersion')}")

    # Quality checks on the results
    if suppliers:
        # Check that no supplier has obviously wrong industry
        agro_suppliers = [s for s in suppliers if any(kw in (s.get("description", "") or "").lower() for kw in ["agriculture", "agro", "farming", "seed processing", "poultry"])]
        check("no agro suppliers in mineral query", len(agro_suppliers) == 0, f"found {len(agro_suppliers)} agro suppliers")

        # Check confidence distribution
        avg_conf = sum(s.get("confidence", 0) for s in suppliers) / len(suppliers)
        check("average confidence > 30", avg_conf > 30, f"avg: {avg_conf:.1f}")

        # Print top 10
        print(f"\n  Top 15 suppliers:")
        for i, s in enumerate(suppliers[:15]):
            print(f"    {i+1:2d}. {s['canonicalName']:45s}  conf={s.get('confidence', 0):3d}  domain={s.get('domain', ''):30s}  issue={str(s.get('relevanceIssue', '') or '')[:40]}")


# =========================================================================
# MAIN
# =========================================================================
def main():
    print("=" * 70)
    print("  VendorHub Smart Search Algorithm Test Suite")
    print("=" * 70)

    test_intent_extraction()
    test_structured_filtering()
    test_weighted_ranking()
    test_semantic_matching()
    test_capacity_parsing()
    test_domain_blocking()
    test_top_selection()

    print(f"\n{'=' * 70}")
    print(f"  Unit Tests: {PASS} passed, {FAIL} failed")
    print(f"{'=' * 70}")

    # Run E2E if --e2e flag is passed
    if "--e2e" in sys.argv:
        asyncio.run(test_e2e_integration())

    print(f"\n{'=' * 70}")
    print(f"  FINAL: {PASS} passed, {FAIL} failed")
    if FAIL > 0:
        print(f"  !!! {FAIL} TESTS FAILED !!!")
    else:
        print(f"  ALL TESTS PASSED")
    print(f"{'=' * 70}")

    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
