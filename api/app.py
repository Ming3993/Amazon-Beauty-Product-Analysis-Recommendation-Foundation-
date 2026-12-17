"""
Production-Ready Real-Time Recommendation Serving API.
Built with FastAPI, utilizing In-Memory Pre-Computed Caches,
SQLite B-Tree Index, and Sub-Millisecond Fallback Routing.
"""

import html
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from contextlib import asynccontextmanager
import psutil
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

# Ensure project root in python path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.sequential_recommender import SequentialRecommender
from src.market_basket_analysis import load_data, extract_baskets, mine_association_rules
from src.enrich_metadata import get_product_metadata, enrich_asins
from src.rfm_segmentation import RFMSegmenter

TEMPLATE_PATH = Path(__file__).parent / "templates" / "index.html"

# Global state container for precomputed components
state: Dict[str, Any] = {}


def normalize_image_url(url: Optional[str]) -> str:
    """Upgrade legacy HTTP Amazon image URLs to HTTPS to prevent mixed-content blocking."""
    if not url or not isinstance(url, str):
        return ""
    cleaned = url.strip()
    if cleaned.startswith("http://ecx.images-amazon.com/"):
        return cleaned.replace("http://ecx.images-amazon.com/", "https://images-na.ssl-images-amazon.com/", 1)
    if cleaned.startswith("http://"):
        return "https://" + cleaned[len("http://"):]
    return cleaned


def _clean_profile(profile: Optional[dict]) -> Optional[dict]:
    if not profile:
        return None
    return {
        "user_id": str(profile.get("user_id", "")),
        "segment": str(profile.get("segment", "New / Anonymous Visitor")),
        "recency_days": int(profile.get("recency_days", 0)),
        "frequency_orders": int(profile.get("frequency_orders", 0)),
        "estimated_spend_usd": round(float(profile.get("estimated_spend_usd", 0.0)), 2),
        "avg_satisfaction": round(float(profile.get("avg_satisfaction", 0.0)), 2),
        "business_action": str(profile.get("business_action", "")),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load pre-computed caches and models on startup."""
    print("[*] Starting Recommendation Serving Engine...")
    t_start = time.time()

    data_path = os.path.join(PROJECT_ROOT, "data/processed/dataset.npz")
    db_path = os.path.join(PROJECT_ROOT, "data/processed/products_metadata.db")
    state["db_path"] = db_path

    # 1. Load Dataset & Build O(1) User History Index (CSR-style)
    print("  -> Loading interaction matrix...")
    user_idx, prod_idx, time_col, prod_map, user_map = load_data(data_path)
    state["user_map"] = user_map
    state["prod_map"] = prod_map
    state["user_to_idx"] = {str(uid): i for i, uid in enumerate(user_map)}

    user_counts = np.bincount(user_idx, minlength=len(user_map))
    state["user_counts"] = user_counts

    order = np.lexsort((time_col, user_idx))
    indptr = np.zeros(len(user_map) + 1, dtype=np.int64)
    np.cumsum(user_counts, out=indptr[1:])
    state["user_indptr"] = indptr
    state["sorted_prods"] = prod_idx[order]

    # 2. Initialize Sequential Recommender & Market Basket Rules first (for graph-connected cold-start)
    print("  -> Initializing Sequential Markov Transitions...")
    seq_rec = SequentialRecommender(db_path=db_path)
    seq_rec.fit(data_path)
    state["seq_rec"] = seq_rec

    print("  -> Mining Market Basket Association Rules (Combo Lookup)...")
    baskets = extract_baskets(user_idx, prod_idx, time_col)
    _, fbt_lookup, _ = mine_association_rules(baskets, prod_map, min_item_count=10, min_pair_count=5)
    state["fbt_lookup"] = fbt_lookup

    # 3. Precompute Top Bayesian Average Products with Catalog Hygiene + Graph Connectivity
    print("  -> Precomputing Bayesian Average ranking for Cold-Start...")
    data = np.load(data_path, allow_pickle=True)
    rating_col = data["rating_col"]
    prod_counts = np.bincount(prod_idx, minlength=len(prod_map))
    prod_sums = np.bincount(prod_idx, weights=rating_col, minlength=len(prod_map))
    valid_mask = prod_counts > 0
    prod_means = np.zeros(len(prod_counts))
    prod_means[valid_mask] = prod_sums[valid_mask] / prod_counts[valid_mask]
    m = np.quantile(prod_counts[valid_mask], 0.90)
    C = np.mean(rating_col)
    bayesian_scores = (prod_counts / (prod_counts + m)) * prod_means + (m / (prod_counts + m)) * C
    top_cold_indices = np.argsort(bayesian_scores)[::-1]

    cold_items = []
    for idx in top_cold_indices:
        if prod_counts[idx] < 100:
            continue
        asin = str(prod_map[idx])
        # Ensure strong graph connectivity so cold-start clicks never lead to dead ends
        if len(fbt_lookup.get(asin, [])) < 3:
            continue
        if len(seq_rec.recommend_next(asin, top_k=3)) < 3:
            continue
        meta = get_product_metadata(asin, db_path)
        title = html.unescape((meta.get("title") or "").strip())
        brand = html.unescape((meta.get("brand") or "").strip())
        price = float(meta.get("price") or 0.0)
        img_url = normalize_image_url(meta.get("image_url"))
        if not brand or brand in ("N/A", "None") or not title or len(title) > 140 or price <= 0 or not img_url:
            continue
        meta["title"] = title
        meta["brand"] = brand
        meta["image_url"] = img_url
        cold_items.append(meta)
        if len(cold_items) >= 30:
            break
    state["cold_fallback_items"] = cold_items

    # 4. Precompute RFM Segmentation
    print("  -> Initializing RFM Customer Profile lookup...")
    rfm_segmenter = RFMSegmenter(data_path, db_path)
    state["rfm_segmenter"] = rfm_segmenter

    elapsed = time.time() - t_start
    mem_mb = psutil.Process().memory_info().rss / (1024 * 1024)
    print(f"[+] Recommendation Engine ready in {elapsed:.2f}s! Memory RSS: {mem_mb:.1f} MB\n")
    yield
    print("[*] Shutting down Recommendation Serving Engine...")
    state.clear()


app = FastAPI(
    title="Amazon Beauty Recommender API",
    description="Low-Latency Real-Time Serving Layer for Multi-Strategy E-Commerce Recommendations",
    version="1.1.0",
    lifespan=lifespan,
)


# --- Schemas ---
class ProductItem(BaseModel):
    asin: str
    title: str
    brand: Optional[str] = "N/A"
    price: Optional[float] = 0.0
    category: Optional[str] = "N/A"
    image_url: Optional[str] = ""
    score: Optional[float] = None
    strategy: Optional[str] = None


class RecommendationResponse(BaseModel):
    user_id: str
    user_segment: str
    strategy_applied: str
    latency_ms: float
    user_profile: Optional[Dict[str, Any]] = None
    recent_history: List[Dict[str, str]] = []
    recommendations: List[ProductItem]


class NextItemResponse(BaseModel):
    source_asin: str
    source_title: str
    source_brand: str
    source_price: float
    source_category: str
    source_image_url: str
    latency_ms: float
    next_items: List[dict]


class BasketComboResponse(BaseModel):
    target_asin: str
    target_title: str
    target_brand: str
    target_price: float
    target_image_url: str
    latency_ms: float
    combo_items: List[dict]


class HealthResponse(BaseModel):
    status: str
    memory_rss_mb: float
    total_users_indexed: int
    total_products_indexed: int
    uptime_status: str


# --- Demo UI ---
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def demo_ui():
    """Serve the interactive walkthrough UI."""
    return TEMPLATE_PATH.read_text(encoding="utf-8")


# --- Endpoints ---
@app.get("/health", response_model=HealthResponse)
def health_check():
    """Health and memory status endpoint."""
    mem_mb = psutil.Process().memory_info().rss / (1024 * 1024)
    return {
        "status": "healthy",
        "memory_rss_mb": round(mem_mb, 1),
        "total_users_indexed": len(state.get("user_map", [])),
        "total_products_indexed": len(state.get("prod_map", [])),
        "uptime_status": "operational",
    }


@app.get("/recommend/{user_id}", response_model=RecommendationResponse)
def get_recommendations(user_id: str, top_k: int = Query(default=10, ge=1, le=20)):
    """
    Get recommendations for user_id.
    - Cold Users (< 2 interactions or unseen) -> Bayesian Average Fallback.
    - Warm Users (>= 2 interactions) -> History-based Hybrid (Sequential + Market Basket) with Bayesian backfill.
    """
    t0 = time.perf_counter()
    db_path = state["db_path"]
    user_to_idx = state["user_to_idx"]
    user_counts = state["user_counts"]
    rfm_segmenter = state["rfm_segmenter"]

    raw_profile = rfm_segmenter.get_user_profile(user_id)
    profile = _clean_profile(raw_profile)
    segment = profile["segment"] if profile else "New / Anonymous Visitor"
    recent_history: List[Dict[str, str]] = []

    if user_id not in user_to_idx or user_counts[user_to_idx[user_id]] < 2:
        raw_items = state["cold_fallback_items"][:top_k]
        strategy = "Bayesian Average (Cold-Start Fallback)"
        recs = [
            ProductItem(
                asin=str(item["asin"]),
                title=item["title"],
                brand=item.get("brand") or "N/A",
                price=float(item.get("price") or 0.0),
                category=item.get("category") or "N/A",
                image_url=normalize_image_url(item.get("image_url")),
                strategy="Bayesian Ranking",
            )
            for item in raw_items
        ]
    else:
        u_idx = user_to_idx[user_id]
        indptr = state["user_indptr"]
        sorted_prods = state["sorted_prods"]
        prod_map = state["prod_map"]
        seq_rec = state["seq_rec"]
        fbt_lookup = state["fbt_lookup"]

        seen_pidxs = sorted_prods[indptr[u_idx]:indptr[u_idx + 1]]
        seen_asins = {str(prod_map[p]) for p in seen_pidxs}
        recent_asins = [str(prod_map[p]) for p in seen_pidxs[::-1][:5]]

        recent_meta = enrich_asins(recent_asins[:3], db_path)
        recent_history = [
            {"asin": a, "title": recent_meta.get(a, {}).get("title") or a}
            for a in recent_asins[:3]
        ]

        candidates: Dict[str, tuple] = {}  # asin -> (score, strategy_label)
        for rank, anchor in enumerate(recent_asins):
            recency_weight = 1.0 / (rank + 1)
            for item in seq_rec.recommend_next(anchor, top_k=5):
                cand = str(item["asin"])
                if cand not in seen_asins:
                    score = float(item["probability"]) * recency_weight
                    prev = candidates.get(cand)
                    if not prev or score > prev[0]:
                        candidates[cand] = (score, "Sequential Markov")

            for rel_asin, _cnt, conf, lift in fbt_lookup.get(anchor, [])[:5]:
                cand = str(rel_asin)
                if cand not in seen_asins:
                    score = float(conf) * min(float(lift), 10.0) * 0.1 * recency_weight
                    prev = candidates.get(cand)
                    if not prev or score > prev[0]:
                        candidates[cand] = (score, "Market Basket")

        ranked = sorted(candidates.items(), key=lambda kv: kv[1][0], reverse=True)[:top_k]
        cand_meta = enrich_asins([asin for asin, _ in ranked], db_path)

        recs = []
        used = set(seen_asins)
        for asin, (score, strat) in ranked:
            meta = cand_meta.get(asin, {})
            recs.append(
                ProductItem(
                    asin=asin,
                    title=meta.get("title") or asin,
                    brand=meta.get("brand") or "N/A",
                    price=float(meta.get("price") or 0.0),
                    category=meta.get("category") or "N/A",
                    image_url=normalize_image_url(meta.get("image_url")),
                    score=round(score, 4),
                    strategy=strat,
                )
            )
            used.add(asin)

        if len(recs) < top_k:
            for item in state["cold_fallback_items"]:
                asin = str(item["asin"])
                if asin in used:
                    continue
                recs.append(
                    ProductItem(
                        asin=asin,
                        title=item["title"],
                        brand=item.get("brand") or "N/A",
                        price=float(item.get("price") or 0.0),
                        category=item.get("category") or "N/A",
                        image_url=normalize_image_url(item.get("image_url")),
                        strategy="Bayesian Backfill",
                    )
                )
                used.add(asin)
                if len(recs) >= top_k:
                    break

        personalized_count = len(ranked)
        if personalized_count == 0:
            strategy = "RFM Lifecycle Routing + Bayesian Fallback (Sparse History)"
        elif personalized_count < top_k:
            strategy = f"Hybrid ({personalized_count} Personalized + {top_k - personalized_count} Bayesian Backfill)"
        else:
            strategy = "Hybrid Personalized (Sequential + Market Basket)"

    latency_ms = (time.perf_counter() - t0) * 1000
    return {
        "user_id": user_id,
        "user_segment": segment,
        "strategy_applied": strategy,
        "latency_ms": round(latency_ms, 4),
        "user_profile": profile,
        "recent_history": recent_history,
        "recommendations": recs,
    }


@app.get("/next-item/{asin}", response_model=NextItemResponse)
def get_next_item_recommendation(asin: str, top_k: int = Query(default=5, ge=1, le=10)):
    """Predict sequential progression (Item_t -> Item_t+1) within 90 days."""
    t0 = time.perf_counter()
    db_path = state["db_path"]
    seq_rec = state["seq_rec"]
    source_meta = get_product_metadata(asin, db_path)

    if not source_meta or source_meta.get("title") == "N/A":
        raise HTTPException(status_code=404, detail=f"ASIN {asin} not found in catalog.")

    raw_next = seq_rec.recommend_next(asin, top_k=top_k)
    rel_asins = [str(item["asin"]) for item in raw_next]
    meta_dict = enrich_asins(rel_asins, db_path)

    next_items = []
    for item in raw_next:
        rel_asin = str(item["asin"])
        meta = meta_dict.get(rel_asin, {})
        next_items.append({
            "asin": rel_asin,
            "title": str(item.get("title") or meta.get("title") or "N/A"),
            "brand": str(item.get("brand") or meta.get("brand") or "N/A"),
            "price": float(item.get("price") or meta.get("price") or 0.0),
            "category": str(item.get("category") or meta.get("category") or "N/A"),
            "image_url": normalize_image_url(meta.get("image_url")),
            "transition_count": int(item.get("transition_count", 0)),
            "probability": float(item.get("probability", 0.0)),
        })

    latency_ms = (time.perf_counter() - t0) * 1000
    return {
        "source_asin": asin,
        "source_title": source_meta.get("title") or "N/A",
        "source_brand": source_meta.get("brand") or "N/A",
        "source_price": float(source_meta.get("price") or 0.0),
        "source_category": source_meta.get("category") or "N/A",
        "source_image_url": normalize_image_url(source_meta.get("image_url")),
        "latency_ms": round(latency_ms, 4),
        "next_items": next_items,
    }


@app.get("/basket-combo/{asin}", response_model=BasketComboResponse)
def get_basket_combo(asin: str, top_k: int = Query(default=3, ge=1, le=10)):
    """Retrieve frequently bought together items based on Market Basket Association Rules."""
    t0 = time.perf_counter()
    db_path = state["db_path"]
    fbt_lookup = state["fbt_lookup"]
    source_meta = get_product_metadata(asin, db_path)

    if not source_meta or source_meta.get("title") == "N/A":
        raise HTTPException(status_code=404, detail=f"ASIN {asin} not found in catalog.")

    suggestions = fbt_lookup.get(asin, [])[:top_k]
    rel_asins = [str(s[0]) for s in suggestions]
    meta_dict = enrich_asins(rel_asins, db_path)

    combo_items = []
    for rel_asin, cnt, conf, lift in suggestions:
        rel_str = str(rel_asin)
        meta = meta_dict.get(rel_str, {})
        combo_items.append({
            "asin": rel_str,
            "title": meta.get("title") or "N/A",
            "brand": meta.get("brand") or "N/A",
            "price": float(meta.get("price") or 0.0),
            "category": meta.get("category") or "N/A",
            "image_url": normalize_image_url(meta.get("image_url")),
            "co_occurrence_count": int(cnt),
            "confidence": round(float(conf), 4),
            "lift": round(float(lift), 2),
        })

    latency_ms = (time.perf_counter() - t0) * 1000
    return {
        "target_asin": asin,
        "target_title": source_meta.get("title") or "N/A",
        "target_brand": source_meta.get("brand") or "N/A",
        "target_price": float(source_meta.get("price") or 0.0),
        "target_image_url": normalize_image_url(source_meta.get("image_url")),
        "latency_ms": round(latency_ms, 4),
        "combo_items": combo_items,
    }
