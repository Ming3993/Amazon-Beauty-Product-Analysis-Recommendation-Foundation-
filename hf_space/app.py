"""
Hugging Face Spaces (Gradio SDK) entry point for Amazon Beauty Recommender.
Reuses the core NumPy/SQLite modules from `src/` with automatic dataset bootstrap.
"""

import html
import os
import sys
import time
import urllib.request
from typing import Any, Dict, List, Tuple

import gradio as gr
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.enrich_metadata import enrich_asins, get_product_metadata
from src.market_basket_analysis import extract_baskets, load_data, mine_association_rules
from src.rfm_segmentation import RFMSegmenter
from src.sequential_recommender import SequentialRecommender

DATA_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "dataset.npz")
DB_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "products_metadata.db")


def ensure_assets() -> None:
    """Download/build required data artifacts on first boot in HF Spaces."""
    os.makedirs(os.path.join(PROJECT_ROOT, "data", "processed"), exist_ok=True)
    os.makedirs(os.path.join(PROJECT_ROOT, "data", "raw"), exist_ok=True)

    if not os.path.exists(DB_PATH):
        from src.enrich_metadata import build_metadata_database
        print("[bootstrap] Building products_metadata.db from CDN...")
        build_metadata_database()

    if not os.path.exists(DATA_PATH):
        url = os.environ.get("DATASET_NPZ_URL", "").strip()
        if not url:
            raise RuntimeError(
                "Missing data/processed/dataset.npz and DATASET_NPZ_URL env variable is not set."
            )
        print("[bootstrap] Downloading dataset.npz from DATASET_NPZ_URL...")
        urllib.request.urlretrieve(url, DATA_PATH)


def normalize_image_url(url: str) -> str:
    if not url or not isinstance(url, str):
        return ""
    cleaned = url.strip()
    if cleaned.startswith("http://ecx.images-amazon.com/"):
        return cleaned.replace(
            "http://ecx.images-amazon.com/", "https://images-na.ssl-images-amazon.com/", 1
        )
    if cleaned.startswith("http://"):
        return "https://" + cleaned[len("http://"):]
    return cleaned


def clean_text(raw: Any) -> str:
    if not raw:
        return "N/A"
    return " ".join(html.unescape(str(raw)).split()).strip() or "N/A"


def init_engine() -> Dict[str, Any]:
    ensure_assets()
    t0 = time.time()
    user_idx, prod_idx, time_col, prod_map, user_map = load_data(DATA_PATH)
    user_to_idx = {str(uid): i for i, uid in enumerate(user_map)}
    user_counts = np.bincount(user_idx, minlength=len(user_map))

    order = np.lexsort((time_col, user_idx))
    indptr = np.zeros(len(user_map) + 1, dtype=np.int64)
    np.cumsum(user_counts, out=indptr[1:])
    sorted_prods = prod_idx[order]

    seq_rec = SequentialRecommender(db_path=DB_PATH)
    seq_rec.fit(DATA_PATH)

    baskets = extract_baskets(user_idx, prod_idx, time_col)
    _, fbt_lookup, _ = mine_association_rules(baskets, prod_map, min_item_count=10, min_pair_count=5)

    data = np.load(DATA_PATH, allow_pickle=True)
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

    cold_items: List[Dict[str, Any]] = []
    for idx in top_cold_indices:
        if prod_counts[idx] < 100:
            continue
        asin = str(prod_map[idx])
        if len(fbt_lookup.get(asin, [])) < 3 or len(seq_rec.recommend_next(asin, top_k=3)) < 3:
            continue
        meta = get_product_metadata(asin, DB_PATH)
        title = clean_text(meta.get("title"))
        brand = clean_text(meta.get("brand"))
        price = float(meta.get("price") or 0.0)
        img_url = normalize_image_url(meta.get("image_url") or "")
        if brand in ("N/A", "None", "") or title == "N/A" or len(title) > 140 or price <= 0 or not img_url:
            continue
        meta["title"] = title
        meta["brand"] = brand
        meta["image_url"] = img_url
        cold_items.append(meta)
        if len(cold_items) >= 30:
            break

    rfm_segmenter = RFMSegmenter(DATA_PATH, DB_PATH)
    print(f"[+] HF Space Engine ready in {time.time() - t0:.2f}s")
    return {
        "user_map": user_map,
        "prod_map": prod_map,
        "user_to_idx": user_to_idx,
        "user_counts": user_counts,
        "user_indptr": indptr,
        "sorted_prods": sorted_prods,
        "seq_rec": seq_rec,
        "fbt_lookup": fbt_lookup,
        "cold_fallback_items": cold_items,
        "rfm_segmenter": rfm_segmenter,
    }


ENGINE = init_engine()


def render_cards_html(items: List[Dict[str, Any]], header_note: str) -> str:
    if not items:
        return f"<p><strong>{html.escape(header_note)}</strong></p><p>No matching recommendations found.</p>"
    cards = []
    for it in items:
        title = html.escape(clean_text(it.get("title")))
        brand = html.escape(clean_text(it.get("brand")))
        asin = html.escape(str(it.get("asin", "")))
        price = float(it.get("price") or 0.0)
        price_str = f"${price:.2f}" if price > 0 else "N/A"
        badge = html.escape(str(it.get("badge", "")))
        img = normalize_image_url(it.get("image_url") or "")
        img_tag = (
            f'<img src="{html.escape(img)}" style="max-height:110px;max-width:100%;object-fit:contain;" />'
            if img
            else '<span style="color:#71717a;font-size:12px;">No Image</span>'
        )
        cards.append(
            f"""
            <div style="border:1px solid #e2dfd7;border-radius:10px;padding:12px;background:#fff;display:flex;flex-direction:column;gap:8px;">
              <div style="height:120px;display:flex;align-items:center;justify-content:center;background:#fff;border-radius:6px;">{img_tag}</div>
              <div style="font-family:monospace;font-size:11px;color:#71717a;">{asin} &middot; {brand}</div>
              <div style="font-size:13px;font-weight:600;color:#18181b;line-height:1.35;">{title[:90]}</div>
              <div style="margin-top:auto;display:flex;justify-content:space-between;align-items:center;font-size:12px;padding-top:6px;border-top:1px solid #f0eee8;">
                <strong>{price_str}</strong>
                <span style="background:#e8f3ef;color:#0e6e55;padding:2px 7px;border-radius:4px;font-family:monospace;font-size:11px;">{badge}</span>
              </div>
            </div>
            """
        )
    return (
        f'<div style="margin-bottom:10px;font-size:13px;color:#18181b;">{header_note}</div>'
        f'<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:12px;">'
        + "".join(cards)
        + "</div>"
    )


def run_recommend(user_id: str, top_k: int = 6) -> str:
    t0 = time.perf_counter()
    uid = (user_id or "").strip()
    user_to_idx = ENGINE["user_to_idx"]
    user_counts = ENGINE["user_counts"]
    rfm = ENGINE["rfm_segmenter"]
    profile = rfm.get_user_profile(uid)
    segment = profile["segment"] if profile else "New / Anonymous Visitor"

    if uid not in user_to_idx or user_counts[user_to_idx[uid]] < 2:
        items = [dict(x, badge="Bayesian Ranking") for x in ENGINE["cold_fallback_items"][:top_k]]
        strategy = "Bayesian Average (Cold-Start Fallback)"
    else:
        u_idx = user_to_idx[uid]
        indptr = ENGINE["user_indptr"]
        sorted_prods = ENGINE["sorted_prods"]
        prod_map = ENGINE["prod_map"]
        seen_pidxs = sorted_prods[indptr[u_idx]:indptr[u_idx + 1]]
        seen_asins = {str(prod_map[p]) for p in seen_pidxs}
        recent_asins = [str(prod_map[p]) for p in seen_pidxs[::-1][:5]]

        candidates: Dict[str, Tuple[float, str]] = {}
        for rank, anchor in enumerate(recent_asins):
            w = 1.0 / (rank + 1)
            for it in ENGINE["seq_rec"].recommend_next(anchor, top_k=5):
                c = str(it["asin"])
                if c not in seen_asins:
                    s = float(it["probability"]) * w
                    if c not in candidates or s > candidates[c][0]:
                        candidates[c] = (s, "Sequential Markov")
            for rel, _cnt, conf, lift in ENGINE["fbt_lookup"].get(anchor, [])[:5]:
                c = str(rel)
                if c not in seen_asins:
                    s = float(conf) * min(float(lift), 10.0) * 0.1 * w
                    if c not in candidates or s > candidates[c][0]:
                        candidates[c] = (s, "Market Basket")

        ranked = sorted(candidates.items(), key=lambda kv: kv[1][0], reverse=True)[:top_k]
        meta_map = enrich_asins([a for a, _ in ranked], DB_PATH)
        items = []
        used = set(seen_asins)
        for asin, (_sc, strat) in ranked:
            m = dict(meta_map.get(asin, {"asin": asin, "title": asin}))
            m["asin"] = asin
            m["badge"] = strat
            items.append(m)
            used.add(asin)
        for fb in ENGINE["cold_fallback_items"]:
            if len(items) >= top_k:
                break
            if str(fb["asin"]) not in used:
                items.append(dict(fb, badge="Bayesian Backfill"))
                used.add(str(fb["asin"]))
        strategy = "Hybrid Personalized (Sequential + Market Basket + Backfill)"

    lat = (time.perf_counter() - t0) * 1000
    note = f"<strong>Segment:</strong> {html.escape(segment)} &nbsp;|&nbsp; <strong>Strategy:</strong> {html.escape(strategy)} &nbsp;|&nbsp; <strong>Latency:</strong> {lat:.2f} ms"
    return render_cards_html(items, note)


def run_next_item(asin: str, top_k: int = 6) -> str:
    t0 = time.perf_counter()
    a = (asin or "").strip()
    raw = ENGINE["seq_rec"].recommend_next(a, top_k=top_k)
    meta_map = enrich_asins([str(x["asin"]) for x in raw], DB_PATH)
    items = []
    for x in raw:
        ra = str(x["asin"])
        m = dict(meta_map.get(ra, {}), **x)
        m["badge"] = f"P={float(x['probability'])*100:.1f}% ({x['transition_count']})"
        items.append(m)
    lat = (time.perf_counter() - t0) * 1000
    return render_cards_html(items, f"<strong>Anchor ASIN:</strong> {html.escape(a)} &nbsp;|&nbsp; <strong>Latency:</strong> {lat:.2f} ms")


def run_basket_combo(asin: str, top_k: int = 6) -> str:
    t0 = time.perf_counter()
    a = (asin or "").strip()
    sugg = ENGINE["fbt_lookup"].get(a, [])[:top_k]
    meta_map = enrich_asins([str(s[0]) for s in sugg], DB_PATH)
    items = []
    for rel, cnt, _conf, lift in sugg:
        m = dict(meta_map.get(str(rel), {"asin": str(rel), "title": str(rel)}))
        m["asin"] = str(rel)
        m["badge"] = f"Lift {float(lift):.1f}x ({cnt})"
        items.append(m)
    lat = (time.perf_counter() - t0) * 1000
    return render_cards_html(items, f"<strong>Anchor ASIN:</strong> {html.escape(a)} &nbsp;|&nbsp; <strong>Latency:</strong> {lat:.2f} ms")


with gr.Blocks(title="Amazon Beauty Recommendation Engine") as demo:
    gr.Markdown(
        "# Amazon Beauty Recommendation Engine\n"
        "Built on **2.02M+ reviews** with **pure NumPy**, **SQLite B-Tree indexing**, **RFM Segmentation**, **Markov Transitions**, and **Market Basket Analysis**."
    )
    with gr.Tab("01–02. User Recommendation (Cold-Start & RFM)"):
        u_in = gr.Textbox(label="User ID", value="NEW_VISITOR_999")
        gr.Examples(
            examples=[["NEW_VISITOR_999"], ["A00338282E99B8OR2JYTZ"], ["A0010876CNE3ILIM9HV0"], ["A004205218STRNUW6PPPA"]],
            inputs=u_in,
        )
        u_btn = gr.Button("Run Recommendation", variant="primary")
        u_out = gr.HTML()
        u_btn.click(run_recommend, inputs=[u_in], outputs=u_out)

    with gr.Tab("03. Sequential Next-Item"):
        n_in = gr.Textbox(label="Product ASIN", value="B007O7AZBG")
        gr.Examples(examples=[["B007O7AZBG"], ["B001MA0QY2"], ["B007Q0WW0S"]], inputs=n_in)
        n_btn = gr.Button("Predict Next-Item", variant="primary")
        n_out = gr.HTML()
        n_btn.click(run_next_item, inputs=[n_in], outputs=n_out)

    with gr.Tab("04. Basket Combo (Frequently Bought Together)"):
        b_in = gr.Textbox(label="Product ASIN", value="B004OHQR1Q")
        gr.Examples(examples=[["B004OHQR1Q"], ["B007O7AZBG"], ["B004TSFBNK"]], inputs=b_in)
        b_btn = gr.Button("Find Basket Combo", variant="primary")
        b_out = gr.HTML()
        b_btn.click(run_basket_combo, inputs=[b_in], outputs=b_out)

if __name__ == "__main__":
    demo.launch()
