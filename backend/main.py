from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Dict, List

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from .ai import Gemini
from .config import Settings, get_settings
from .db import get_store, init_store
from .models import AnalyzeBulkRequest, AnalyzeRequest, AskRequest, DetailsRequest, RankRequest, SearchFilters
from .scraper import Scraper
from .search import SearchClient
from .services import analyze_supplier, discover_suppliers
from .utils import now_ms


settings = get_settings()
store = init_store(settings)
app = FastAPI(title="VendorHub API", version="4.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

public_dir = Path(__file__).resolve().parents[1] / "public"
if public_dir.exists():
    app.mount("/static", StaticFiles(directory=public_dir / "static"), name="static")


@app.on_event("startup")
async def startup() -> None:
    await store.connect()


@app.on_event("shutdown")
async def shutdown() -> None:
    await store.close()


def deps(config: Settings = Depends(get_settings)) -> Dict[str, Any]:
    return {
        "settings": config,
        "ai": Gemini(config),
        "search": SearchClient(config),
        "scraper": Scraper(config),
        "store": get_store(),
    }


@app.get("/")
async def index():
    html = load_index_html()
    return Response(content=html, media_type="text/html", status_code=200)


@app.get("/favicon.ico")
async def favicon() -> RedirectResponse:
    return RedirectResponse(url="/static/favicon.svg", status_code=301)


@app.get("/api/health")
async def health(ctx: Dict[str, Any] = Depends(deps)) -> Dict[str, Any]:
    config: Settings = ctx["settings"]
    db = ctx["store"]
    return {
        "ok": True,
        "version": "4.0.0",
        "backend": "FastAPI",
        "database": "mongodb" if db.using_mongo else "memory-fallback",
        "configured": {
            "mongodb": bool(config.mongodb_uri),
            "mongodbConnected": db.using_mongo,
            "gemini": bool(config.gemini_api_key),
            "serper": bool(config.serper_api_key),
            "jina": bool(config.jina_api_key),
        },
        "apiBaseUrl": config.api_base_url,
        "databaseError": "" if db.using_mongo else db.connection_error,
        "message": "Ready" if db.using_mongo else "MongoDB is not connected; using in-memory fallback for this process.",
    }


@app.post("/api/discover", status_code=202)
async def start_discovery(
    body: SearchFilters,
    background: BackgroundTasks,
    ctx: Dict[str, Any] = Depends(deps),
) -> Dict[str, str]:
    if len(body.query.strip()) < 2:
        raise HTTPException(status_code=400, detail="Query is required.")
    require_search_config(ctx["settings"])
    job_id = f"discover_{now_ms()}_{uuid.uuid4().hex[:8]}"
    job = {
        "jobId": job_id,
        "status": "queued",
        "stage": "Queued for supplier discovery...",
        "progress": 0,
        "filters": body.model_dump(),
        "suppliers": [],
        "totalFound": 0,
        "createdAt": now_ms(),
        "updatedAt": now_ms(),
    }
    await ctx["store"].save_job(job)
    background.add_task(run_discovery_job, job_id, body.model_dump(), ctx)
    return {"jobId": job_id, "status": "queued", "message": "Supplier discovery started"}


@app.get("/api/discover/{job_id}")
async def get_discovery(job_id: str, ctx: Dict[str, Any] = Depends(deps)) -> Dict[str, Any]:
    job = await ctx["store"].get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Discovery job not found.")
    return job


async def run_discovery_job(job_id: str, filters: Dict[str, Any], ctx: Dict[str, Any]) -> None:
    async def update(data: Dict[str, Any]) -> None:
        data["updatedAt"] = now_ms()
        await ctx["store"].update_job(job_id, data)

    try:
        result = await discover_suppliers(filters, ctx["ai"], ctx["search"], update)
        await update({
            "status": "completed",
            "stage": f"Discovery complete - found {len(result['suppliers'])} supplier candidates from {result['totalFound']} search results",
            "progress": 100,
            "queryPlan": result["queryPlan"],
            "suppliers": result["suppliers"],
            "totalFound": result["totalFound"],
        })
    except Exception as exc:
        await update({"status": "error", "stage": f"Discovery failed: {exc}", "progress": 0})


@app.post("/api/vendors/rank")
async def rank(body: RankRequest, ctx: Dict[str, Any] = Depends(deps)) -> Dict[str, Any]:
    profiles = await ctx["store"].list_vendors(body.vendorIds)
    if not profiles:
        raise HTTPException(status_code=404, detail="No cached vendor profiles found. Analyze vendors before ranking.")
    top_n = max(1, min(body.topN, len(profiles)))
    try:
        ranking = await ctx["ai"].rank(profiles, body.query, body.objective, top_n)
    except Exception:
        ranking = fallback_ranking(profiles, body.objective)
    names = {p["id"]: p["canonicalName"] for p in profiles}
    for row in ranking:
        row["canonicalName"] = row.get("canonicalName") or names.get(row.get("vendorId"), row.get("vendorId"))
    return {"ranking": ranking[:top_n], "totalProfiles": len(profiles)}


@app.post("/api/vendors/analyze")
async def analyze_one(body: AnalyzeRequest, ctx: Dict[str, Any] = Depends(deps)) -> Dict[str, Any]:
    require_search_config(ctx["settings"])
    result = await analyze_supplier(
        body.supplier.model_dump(),
        body.query,
        ctx["ai"],
        ctx["search"],
        ctx["scraper"],
        ctx["store"],
    )
    return result


@app.post("/api/vendors/analyze-bulk", status_code=202)
async def analyze_bulk(body: AnalyzeBulkRequest, background: BackgroundTasks, ctx: Dict[str, Any] = Depends(deps)) -> Dict[str, Any]:
    require_search_config(ctx["settings"])
    if not body.suppliers:
        raise HTTPException(status_code=400, detail="suppliers array is required.")
    job_id = f"bulk_{now_ms()}_{uuid.uuid4().hex[:8]}"
    job = {
        "jobId": job_id,
        "status": "queued",
        "stage": "Queued for bulk analysis...",
        "progress": 0,
        "query": body.query,
        "supplierIds": [s.id for s in body.suppliers],
        "completed": [],
        "failed": [],
        "createdAt": now_ms(),
        "updatedAt": now_ms(),
    }
    await ctx["store"].save_job(job)
    background.add_task(run_bulk_job, job_id, [s.model_dump() for s in body.suppliers], body.query, ctx)
    return {"jobId": job_id, "status": "queued", "total": len(body.suppliers), "message": "Bulk analysis started"}


@app.get("/api/vendors/analyze-bulk/{job_id}")
async def get_bulk(job_id: str, ctx: Dict[str, Any] = Depends(deps)) -> Dict[str, Any]:
    job = await ctx["store"].get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Bulk analysis job not found.")
    return job


async def run_bulk_job(job_id: str, suppliers: List[Dict[str, Any]], query: str, ctx: Dict[str, Any]) -> None:
    completed: List[str] = []
    completed_profiles: List[str] = []
    failed: List[str] = []
    # Issue 1 Fix: Skip vendors marked as borderline/wrong-industry in bulk analysis
    # This prevents wasting tokens on irrelevant vendors when user hits "Analyse All"
    suppliers_to_analyse = [s for s in suppliers if not s.get("skipBulkAnalyse", False)]
    skipped_count = len(suppliers) - len(suppliers_to_analyse)
    total = len(suppliers_to_analyse)
    for i, supplier in enumerate(suppliers_to_analyse):
        await ctx["store"].update_job(job_id, {
            "status": "scraping",
            "stage": f"Analyzing {i + 1}/{total}: {supplier.get('canonicalName')}",
            "progress": round((i / total) * 90) + 5,
            "completed": completed,
            "failed": failed,
            "updatedAt": now_ms(),
        })
        try:
            result = await analyze_supplier(supplier, query, ctx["ai"], ctx["search"], ctx["scraper"], ctx["store"])
            profile_id = result["profile"]["id"]
            completed_profiles.append(profile_id)
            completed.append(profile_id)
            completed.extend(result["profile"].get("aliases", []))
        except Exception:
            failed.append(supplier.get("id") or supplier.get("canonicalName", "unknown"))
    skip_msg = f" ({skipped_count} borderline/wrong-industry vendors skipped to save tokens)" if skipped_count > 0 else ""
    await ctx["store"].update_job(job_id, {
        "status": "completed",
        "stage": f"Analysis complete - {len(set(completed_profiles))}/{total} vendors analyzed{skip_msg}",
        "progress": 100,
        "completed": sorted(set(completed)),
        "failed": failed,
        "skipped": skipped_count,
        "updatedAt": now_ms(),
    })


@app.get("/api/vendors/{vendor_id}")
async def get_vendor(vendor_id: str, ctx: Dict[str, Any] = Depends(deps)) -> Dict[str, Any]:
    profile = await ctx["store"].get_vendor(vendor_id)
    if not profile:
        raise HTTPException(status_code=404, detail="Vendor profile not found. Run analysis first.")
    return {"profile": profile}


@app.post("/api/vendors/{vendor_id}/details")
async def details(vendor_id: str, body: DetailsRequest, ctx: Dict[str, Any] = Depends(deps)) -> Dict[str, Any]:
    profile = await ctx["store"].get_vendor(vendor_id)
    if not profile:
        raise HTTPException(status_code=404, detail="Vendor profile not found. Analyze this supplier first.")
    try:
        summary_json = await ctx["ai"].summarize_vendor(profile, body.query)
        # Try to parse as structured JSON (Issue 3 fix)
        import json as _json
        try:
            parsed = _json.loads(summary_json)
            spec = parsed.get("spec", {})
            summary_text = parsed.get("summary", "")
            return {"vendorId": profile["id"], "summary": summary_text, "spec": spec, "profile": profile}
        except Exception:
            return {"vendorId": profile["id"], "summary": summary_json, "spec": {}, "profile": profile}
    except Exception:
        return {"vendorId": profile["id"], "summary": fallback_summary(profile), "spec": {}, "profile": profile}


@app.post("/api/vendors/{vendor_id}/ask")
async def ask(vendor_id: str, body: AskRequest, ctx: Dict[str, Any] = Depends(deps)) -> Dict[str, Any]:
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="Question is required.")
    profile = await ctx["store"].get_vendor(vendor_id)
    if not profile:
        raise HTTPException(status_code=404, detail="Vendor profile not found. Analyze this supplier first.")
    try:
        answer = await ctx["ai"].answer_question(profile, body.query, body.question)
    except Exception:
        answer = "I could not run the AI answer right now. The cached raw profile data is still available in the Details drawer."
    return {"vendorId": profile["id"], "answer": answer}


def require_search_config(config: Settings) -> None:
    missing = []
    if not config.gemini_api_key:
        missing.append("GEMINI_API_KEY")
    if not config.serper_api_key:
        missing.append("SERPER_API_KEY")
    if missing:
        raise HTTPException(status_code=400, detail=f"{', '.join(missing)} must be configured in .env.")


def load_index_html() -> str:
    source = Path(__file__).resolve().parents[1] / "public" / "index.html"
    if not source.exists():
        return "<!doctype html><title>VendorHub</title><div id='app'>VendorHub frontend not found.</div>"
    html = source.read_text(encoding="utf-8")
    api_base = "" if settings.api_base_url.rstrip("/") == "http://localhost:8000" else settings.api_base_url.rstrip("/")
    # Only inject the API base URL variable — app.js is already in index.html
    return html.replace(
        '<script>window.VENDORHUB_API_BASE_URL = window.VENDORHUB_API_BASE_URL || "";</script>',
        f"<script>window.VENDORHUB_API_BASE_URL = {json.dumps(api_base)};</script>",
    )


def fallback_summary(profile: Dict[str, Any]) -> str:
    lines = [
        f"**{profile.get('canonicalName')}** ({profile.get('domain') or 'domain unknown'})",
        profile.get("description") or "",
        f"**Product fit:** {profile.get('productFit')}" if profile.get("productFit") else "",
        f"**Location:** {profile.get('location') or profile.get('country')}" if profile.get("location") or profile.get("country") else "",
        f"**Certifications:** {', '.join(profile.get('certifications', []))}" if profile.get("certifications") else "",
        f"**Research data:** {len(profile.get('scrapedPages', []))} pages scraped, {len(profile.get('sources', []))} sources, {len(profile.get('claims', []))} extracted facts.",
    ]
    return "\n".join(line for line in lines if line)


def fallback_ranking(profiles: List[Dict[str, Any]], objective: str) -> List[Dict[str, Any]]:
    ordered = sorted(profiles, key=lambda p: p.get("trustScore") or 0, reverse=True)
    return [
        {
            "vendorId": p["id"],
            "canonicalName": p.get("canonicalName"),
            "rank": i + 1,
            "score": p.get("trustScore") or 50,
            "reason": f"Ranked by cached trust score for objective: {objective}",
            "risks": [] if p.get("scrapedPages") else ["Limited scraped data available"],
            "topFor": p.get("productFit") or "",
        }
        for i, p in enumerate(ordered)
    ]
