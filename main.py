import json
import random
import asyncio
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, List, Dict, Any
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from feature_extractor import extract_engagement_features, EngagementFeatureVector
from deal_scorer import scorer
from recommendation_engine import generate_recovery_recommendation

app = FastAPI(title="DealIQ API", description="Deal Intelligence and Health Scoring Engine")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
STATIC_DIR = BASE_DIR / "static"

# Global state for in-memory live deal pipeline & cache
LIVE_DEALS_CACHE: List[Dict[str, Any]] = []
PROCESSED_LIVE_DEALS: List[Dict[str, Any]] = []
LAST_REFRESHED_ISO: str = datetime.now(timezone.utc).isoformat()


def load_json_data(file_name: str):
    file_path = DATA_DIR / file_name
    if file_path.exists():
        with open(file_path, "r") as f:
            return json.load(f)
    return []


def format_currency(val: float) -> str:
    return f"${val:,.0f}"

def calculate_deal_health(deal: dict) -> dict:
    score = 60.0
    positive_contributors = []
    negative_contributors = []

    # Positive signal additions
    sentiment = str(deal.get("sentiment_trend", "stable")).lower()
    if sentiment == "improving":
        score += 15.0
        positive_contributors.append({"signal": "Improving communication sentiment", "points": "+15"})

    latency = float(deal.get("response_latency_hrs", 0))
    if latency <= 12.0 and latency > 0:
        score += 15.0
        positive_contributors.append({"signal": "Optimal buyer response latency (<=12 hrs)", "points": "+15"})
    elif latency <= 24.0 and latency > 0:
        score += 10.0
        positive_contributors.append({"signal": "Healthy buyer response latency (<=24 hrs)", "points": "+10"})

    stakeholders = int(deal.get("stakeholder_count", 0))
    if stakeholders >= 5:
        score += 20.0
        positive_contributors.append({"signal": f"Strong multi-threaded coverage (Stakeholders Involved: {stakeholders})", "points": "+20"})
    elif stakeholders >= 3:
        score += 10.0
        positive_contributors.append({"signal": f"Multi-threaded account coverage (Stakeholders Involved: {stakeholders})", "points": "+10"})

    deal_size = float(deal.get("deal_size", 0))
    if deal_size >= 250000:
        score += 5.0
        positive_contributors.append({"signal": f"Large deal size ({format_currency(deal_size)})", "points": "+5"})

    comps = int(deal.get("competitor_mentions", 0))
    if comps == 0:
        score += 5.0
        positive_contributors.append({"signal": "Zero competitor mentions logged", "points": "+5"})

    scope_flags = int(deal.get("scope_change_flags", 0))
    if scope_flags == 0:
        score += 5.0
        positive_contributors.append({"signal": "Zero custom scope change flags", "points": "+5"})

    # Deductions
    days = int(deal.get("days_in_stage", 0))
    if days > 90:
        score -= 25.0
        negative_contributors.append({"signal": f"Extended time in stage ({days} days in stage)", "points": "-25"})
    elif days > 45:
        score -= 12.0
        negative_contributors.append({"signal": f"Elevated time in stage ({days} days in stage)", "points": "-12"})

    if latency > 48:
        score -= 20.0
        negative_contributors.append({"signal": f"Elevated buyer response latency ({latency:.1f} hrs)", "points": "-20"})
    elif latency > 24:
        score -= 10.0
        negative_contributors.append({"signal": f"Moderate buyer response latency ({latency:.1f} hrs)", "points": "-10"})

    if sentiment == "declining":
        score -= 25.0
        negative_contributors.append({"signal": "Declining communication sentiment", "points": "-25"})

    if comps >= 3:
        score -= 15.0
        negative_contributors.append({"signal": f"Active competitor presence ({comps} mentions)", "points": "-15"})
    elif comps > 0:
        pts = comps * 4.0
        negative_contributors.append({"signal": f"Competitor presence ({comps} mention(s))", "points": f"-{pts:.0f}"})

    if scope_flags >= 3:
        score -= 15.0
        negative_contributors.append({"signal": f"Multiple scope change flags ({scope_flags} changes)", "points": "-15"})
    elif scope_flags == 1:
        score -= 5.0
        negative_contributors.append({"signal": "Scope adjustment recorded (1 change flag)", "points": "-5"})

    if stakeholders < 2:
        score -= 15.0
        negative_contributors.append({"signal": f"Single-threaded relationship (Stakeholders Involved: {stakeholders})", "points": "-15"})

    if deal_size > 500000 and stakeholders < 3:
        score -= 15.0
        negative_contributors.append({"signal": f"Large deal size with low stakeholder coverage (Stakeholders Involved: {stakeholders})", "points": "-15"})

    raw_calculated_score = round(score, 1)
    
    # Final clamping with positive signal validation
    if raw_calculated_score <= 0.0 and len(positive_contributors) >= 2:
        final_score = 15.0
    else:
        final_score = round(max(0.0, min(100.0, raw_calculated_score)), 1)

    if final_score >= 70:
        risk_level = "Low"
    elif final_score >= 45:
        risk_level = "Medium"
    else:
        risk_level = "High"

    win_probability = round(final_score / 100.0, 2)

    return {
        "health_score": final_score,
        "raw_health_score": raw_calculated_score,
        "risk_level": risk_level,
        "win_probability": win_probability,
        "positive_contributors": positive_contributors,
        "negative_contributors": negative_contributors
    }


def process_single_deal(deal: Dict[str, Any]) -> Dict[str, Any]:
    """Computes health, risk score, and recovery recommendations for a single live deal."""
    health = calculate_deal_health(deal)
    risk_scoring = scorer.score_deal(deal, k=5)
    rec = generate_recovery_recommendation(
        live_deal=deal,
        risk_score=risk_scoring["risk_score"],
        nearest_analogs=risk_scoring["nearest_analogs"]
    )
    if "last_updated" not in deal:
        deal["last_updated"] = datetime.now(timezone.utc).isoformat()
    
    return {**deal, **health, **risk_scoring, "recovery_strategy": rec}


def initialize_live_pipeline():
    global LIVE_DEALS_CACHE, PROCESSED_LIVE_DEALS, LAST_REFRESHED_ISO
    raw_live = load_json_data("live_deals.json")
    now_iso = datetime.now(timezone.utc).isoformat()
    
    LIVE_DEALS_CACHE = []
    PROCESSED_LIVE_DEALS = []
    
    for d in raw_live:
        d_copy = dict(d)
        d_copy["last_updated"] = now_iso
        LIVE_DEALS_CACHE.append(d_copy)
        PROCESSED_LIVE_DEALS.append(process_single_deal(d_copy))
        
    LAST_REFRESHED_ISO = now_iso


# Initialize pipeline on startup
initialize_live_pipeline()


async def live_simulation_scheduler():
    """Background task running every 60 seconds to nudge 5-10 random live deals."""
    global LIVE_DEALS_CACHE, PROCESSED_LIVE_DEALS, LAST_REFRESHED_ISO
    while True:
        await asyncio.sleep(60)
        try:
            if not LIVE_DEALS_CACHE:
                continue

            num_to_nudge = random.randint(5, 10)
            target_indices = random.sample(range(len(LIVE_DEALS_CACHE)), min(num_to_nudge, len(LIVE_DEALS_CACHE)))
            now_iso = datetime.now(timezone.utc).isoformat()

            for idx in target_indices:
                deal = LIVE_DEALS_CACHE[idx]
                
                # Apply random perturbation
                action = random.choice(["latency", "sentiment", "days", "scope"])
                if action == "latency":
                    deal["response_latency_hrs"] = round(max(0.5, deal.get("response_latency_hrs", 12.0) + random.uniform(-10, 15)), 1)
                elif action == "sentiment":
                    deal["sentiment_trend"] = random.choice(["improving", "stable", "declining"])
                elif action == "days":
                    deal["days_in_stage"] = deal.get("days_in_stage", 10) + random.randint(1, 5)
                elif action == "scope":
                    deal["scope_change_flags"] = max(0, deal.get("scope_change_flags", 0) + random.choice([-1, 1]))

                deal["last_updated"] = now_iso
                
                # Re-process ONLY the affected deal
                PROCESSED_LIVE_DEALS[idx] = process_single_deal(deal)

            LAST_REFRESHED_ISO = now_iso
        except Exception as e:
            print(f"[Simulation Scheduler Error]: {e}")


@app.on_event("startup")
async def start_background_simulation():
    asyncio.create_task(live_simulation_scheduler())


@app.get("/api/deals/historical")
def get_historical_deals(
    stage: Optional[str] = None,
    outcome: Optional[str] = None,
    min_size: Optional[float] = None
):
    deals = load_json_data("historical_deals.json")
    filtered = []
    for d in deals:
        if stage and d.get("stage", "").lower() != stage.lower():
            continue
        if outcome and d.get("outcome", "").lower() != outcome.lower():
            continue
        if min_size is not None and d.get("deal_size", 0) < min_size:
            continue
        health = calculate_deal_health(d)
        filtered.append({**d, **health})
    return filtered


@app.get("/api/deals/live")
def get_live_deals(
    stage: Optional[str] = None,
    risk_level: Optional[str] = None,
    min_size: Optional[float] = None
):
    filtered = []
    for processed in PROCESSED_LIVE_DEALS:
        if stage and processed.get("stage", "").lower() != stage.lower():
            continue
        if min_size is not None and processed.get("deal_size", 0) < min_size:
            continue
        if risk_level:
            clean_filter = risk_level.lower().replace("risk", "").strip()
            clean_category = processed["risk_category"].lower().replace("risk", "").strip()
            if clean_filter != clean_category:
                continue

        filtered.append(processed)
        
    return {
        "last_refreshed": LAST_REFRESHED_ISO,
        "deals_count": len(filtered),
        "deals": filtered
    }


@app.get("/api/metrics")
def get_pipeline_metrics():
    historical = load_json_data("historical_deals.json")
    
    # Deduplicate active live deals by unique deal_id
    seen_ids = set()
    active_live_deals = []
    for d in PROCESSED_LIVE_DEALS:
        deal_id = d.get("deal_id")
        outcome = str(d.get("outcome", "in_progress")).lower()
        if deal_id and deal_id not in seen_ids and outcome in ["in_progress", "active", "open"]:
            seen_ids.add(deal_id)
            active_live_deals.append(d)
    
    total_live_value = sum(d.get("deal_size", 0) for d in active_live_deals)
    weighted_pipeline_value = sum(d.get("deal_size", 0) * d["win_probability"] for d in active_live_deals)
    
    high_risk_deals = [d for d in active_live_deals if d.get("risk_category") == "High Risk"]
    med_risk_deals = [d for d in active_live_deals if d.get("risk_category") == "Medium Risk"]
    low_risk_deals = [d for d in active_live_deals if d.get("risk_category") == "Low Risk"]

    high_risk_value = sum(d.get("deal_size", 0) for d in high_risk_deals)
    medium_risk_value = sum(d.get("deal_size", 0) for d in med_risk_deals)
    low_risk_value = sum(d.get("deal_size", 0) for d in low_risk_deals)

    # Pipeline at risk includes High + Medium Risk active deals (risk_score >= 35.0)
    value_at_risk = high_risk_value + medium_risk_value

    avg_health_score = round(sum(d["health_score"] for d in active_live_deals) / max(1, len(active_live_deals)), 1)
    
    won_count = sum(1 for d in historical if d.get("outcome") == "won")
    historical_win_rate = round((won_count / max(1, len(historical))) * 100, 1)

    return {
        "live_deals_count": len(active_live_deals),
        "total_pipeline_value": total_live_value,
        "weighted_pipeline_value": round(weighted_pipeline_value, 2),
        "value_at_risk": round(value_at_risk, 2),
        "high_risk_value": round(high_risk_value, 2),
        "medium_risk_value": round(medium_risk_value, 2),
        "low_risk_value": round(low_risk_value, 2),
        "avg_health_score": avg_health_score,
        "risk_breakdown": {
            "high": len(high_risk_deals),
            "medium": len(med_risk_deals),
            "low": len(low_risk_deals)
        },
        "historical_total": len(historical),
        "historical_win_rate": historical_win_rate,
        "last_refreshed": LAST_REFRESHED_ISO
    }


@app.post("/api/extract-features", response_model=EngagementFeatureVector)
def extract_deal_features(deal_record: Dict[str, Any]):
    return extract_engagement_features(deal_record)


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def read_index():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file, headers={"Cache-Control": "no-cache, no-store, must-revalidate"})
    return {"message": "DealIQ API is running."}
