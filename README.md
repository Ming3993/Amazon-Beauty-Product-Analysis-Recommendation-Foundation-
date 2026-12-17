# Amazon Beauty Product Analysis & Recommendation System

> **Course:** Programming for Data Science - CQ2023/21  
> **Author:** Le Vo Nhat Minh  
> **Student ID:** 22120210  
> **Last Updated:** November 2026

This project explores user behavior and builds an end-to-end **Product Recommendation System** on more than 2 million Amazon beauty product reviews (**Amazon Beauty Ratings**).

It uses **NumPy** as the primary engine for large-array operations, combining implicit matrix factorization (**Implicit ALS**), weighted ranking (**Bayesian Average Rating**), cross-sell rule mining (**Market Basket Analysis**), lifecycle clustering (**RFM Customer Segmentation**), and a containerized **FastAPI** serving layer.

---

## Table of Contents

1. [Overview & Business Problem](#1-overview--business-problem)
2. [Dataset & Metadata Enrichment](#2-dataset--metadata-enrichment)
3. [Methodology & Core Techniques](#3-methodology--core-techniques)
   - [3.1. Preprocessing & Index Encoding with Pure NumPy](#31-preprocessing--index-encoding-with-pure-numpy)
   - [3.2. Exploratory Data Analysis (EDA Insights)](#32-exploratory-data-analysis-eda-insights)
   - [3.3. Bayesian Weighted Ranking (Bayesian Average)](#33-bayesian-weighted-ranking-bayesian-average)
   - [3.4. Top-K Recommendation with Implicit ALS](#34-top-k-recommendation-with-implicit-als)
   - [3.5. Academic Reference Evaluation (5-Core Benchmark)](#35-academic-reference-evaluation-5-core-benchmark)
   - [3.6. Hybrid Recommender Architecture](#36-hybrid-recommender-architecture)
4. [Extended Analytical Modules](#4-extended-analytical-modules)
   - [4.1. Market Basket Analysis & Cross-Selling](#41-market-basket-analysis--cross-selling)
   - [4.2. Customer Segmentation & Churn Prevention (RFM Analysis)](#42-customer-segmentation--churn-prevention-rfm-analysis)
   - [4.3. Out-of-Time Backtesting](#43-out-of-time-backtesting)
   - [4.4. Temporal Dynamics Experiment (Time-Decay Implicit ALS)](#44-temporal-dynamics-experiment-time-decay-implicit-als)
   - [4.5. Sequential Next-Item Recommender](#45-sequential-next-item-recommender)
5. [Engineering Benchmarks](#5-engineering-benchmarks)
   - [5.1. Storage Format & Memory Benchmark](#51-storage-format--memory-benchmark)
   - [5.2. Real-Time Serving Latency SLA](#52-real-time-serving-latency-sla)
6. [Real-Time Serving Layer (FastAPI & Docker)](#6-real-time-serving-layer-fastapi--docker)
7. [Architecture Decision Records (ADRs)](#7-architecture-decision-records-adrs)
8. [Project Structure](#8-project-structure)
9. [Setup & Usage](#9-setup--usage)
10. [Author](#10-author)
11. [Citations](#11-citations)

---

## 1. Overview & Business Problem

On e-commerce platforms such as Amazon, shoppers face *information overload* across hundreds of thousands of items. Building a practical recommendation system here needs to address several recurring challenges:
* **Data Sparsity:** The user-item interaction matrix is more than **99.99%** empty.
* **Cold-Start Problem:** Roughly **73.3%** of users appear with only a single interaction across the dataset.
* **Positivity Bias:** More than **76.9%** of ratings are 4 or 5 stars.
* **Lifecycle Personalization:** Differentiating strategies for VIP customers, promising new buyers, and *At-Risk* users showing signs of churn.

---

## 2. Dataset & Metadata Enrichment

### Core Interaction Data
* **File:** `data/raw/ratings_Beauty.csv` (2,023,070 rating rows).
* **Unique Users:** 1,210,271 users.
* **Unique Items:** 249,274 products (ASIN).
* **Fields:** `UserId`, `ProductId` (ASIN), `Rating` (1.0 - 5.0), `Timestamp` (UNIX time).

### Metadata Enrichment
Interaction records are joined with product metadata from Julian McAuley's research group (Stanford SNAP / UC San Diego):
* **SQLite Database:** `data/processed/products_metadata.db` (62 MB), indexed by ASIN for fast point lookups.
* **Enriched Attributes:** Full product title (*Title*), brand (*Brand*), list price in USD (*Price*), detailed categories (*Category*), and original CDN image URL (*Image URL*).
* **Lookup Module:** `src/enrich_metadata.py`.

---

## 3. Methodology & Core Techniques

### 3.1. Preprocessing & Index Encoding with Pure NumPy
The pipeline in `notebooks/01_data_exploration.ipynb` is implemented with **NumPy** to keep memory usage low:
* **Fast CSV Loader:** `load_csv_np` reads the raw file via standard I/O and loads it into NumPy arrays in 0.26 seconds.
* **Integer Indexing:** Uses `np.unique(..., return_inverse=True)` to map string `UserId` and `ProductId` values into contiguous `int64` indices from $0 \rightarrow N-1$.
* **Storage Format:** Compressed NumPy archive saved at `data/processed/dataset.npz`.

### 3.2. Exploratory Data Analysis (EDA Insights)
1. **Pareto Distribution (80/20):** The top 10% most active users contribute 34.9% of ratings; the top 20% contribute nearly 50%.
2. **Winner-Takes-All Pattern:** The top 1% of products account for 29.2% of ratings; the top 5% account for 55.1% of interactions, leaving a long tail of lightly interacted items.
3. **Positivity Bias:** 5-star ratings make up 61.7% of the dataset; combined 4- and 5-star ratings represent 76.9%.
4. **Temporal Trends:** Review volume grew rapidly between 2011 and 2013, with clear seasonal spikes in January (post-holiday) and July (summer/sunscreen demand).

### 3.3. Bayesian Weighted Ranking (Bayesian Average)
To counter the paradox where a 1-vote 5-star item outranks a 1,000-vote 4.8-star item, the project applies the IMDb Weighted Rating formula:

$$WR = \left( \frac{v}{v+m} \cdot R \right) + \left( \frac{m}{v+m} \cdot C \right)$$

* $R$: Arithmetic mean rating of the product.
* $v$: Number of ratings for the product.
* $m$: Minimum rating threshold (set at the 90th percentile quantile).
* $C$: Mean rating across the entire catalog ($C \approx 4.19$).

This pulls sparsely rated items toward the global mean while surfacing items that pair high ratings with substantial interaction volume (for example, *Jojoba Oil* `B00GJX58PE` reaches $WR = 4.86$).

---

### 3.4. Top-K Recommendation with Implicit ALS
Implemented in `notebooks/03_modeling.ipynb`:
* **Train/Test Split Strategy:** Chronological **Leave-One-Out** using `np.lexsort((time_col, user_idx))`.
* **Warm vs. Cold User Split:**
  * **Warm Users (322,870 users - 26.68%):** Users with $\ge 2$ interactions (at least 1 training interaction to learn preferences).
  * **Cold Users (887,401 users - 73.32%):** Single-interaction users (routed to the Bayesian fallback strategy).
* **Implicit ALS Objective (Hu, Koren & Volinsky, 2008):**
  Minimizes the weighted loss using confidence matrix $c_{ui} = 1 + \alpha \cdot r_{ui}$:
  $$\mathcal{L} = \sum_{u, i} c_{ui} \left( p_{ui} - x_u^T y_i \right)^2 + \lambda \left( \sum_u \|x_u\|_2^2 + \sum_i \|y_i\|_2^2 \right)$$

#### Model Progression:
| Iteration | Precision@10 | HitRate@10 | MAP@10 | Technical Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Fixed ID + Warm Users Eval** | `0.0269` | `26.9%` | `0.0103` | Aligned User $\times$ Item matrix (1.2M x 249k) |
| **Full Catalog + Confidence $\alpha=20$** | **`0.0362`** | **`36.2%`** | **`0.0166`** | +35% lift from confidence weighting |
| **5-Core Benchmark + $\alpha=20$** | **`0.0568`** | **`56.8%`** | **`0.0203`** | 5-Core subset; over half of users hit in Top 10 |

> **Interpreting Precision@10 under Leave-One-Out Evaluation:**  
> Because each user in the test split has **a single target item**, a model that surfaces that item inside the Top 10 achieves at most $1/10 = 10.0\%$ precision.  
> Consequently, the **theoretical upper bound of Precision@10 is $10.0\%$, not $100\%$**.  
> The more intuitive metric here is **$\text{HitRate@10} = \text{Precision@10} \times 10$** (the share of users whose target item appears in the Top 10). Scores of **$36.2\%$** and **$56.8\%$** are substantially above a random-selection baseline (roughly $0.004\%$).

---

### 3.5. Academic Reference Evaluation (5-Core Benchmark)
For comparison against common academic setups:
* Recursively filters for users with $\ge 5$ ratings and items with $\ge 5$ votes.
* Reduces the catalog from **$249,274$ items to $13,317$ items** ($23,746$ users).
* Achieves **$\text{Precision@10} = 5.68\%$** and **$\text{HitRate@10} = 56.8\%$**, indicating stronger ranking quality on the denser subset.

---

### 3.6. Hybrid Recommender Architecture
Implemented via the `HybridRecommender` class in `notebooks/03_modeling.ipynb`:
* **Warm Users:** Queries the ALS model for personalized Top-10 recommendations from learned latent factors.
* **Cold or Anonymous Users:** Routes requests to a **fallback** list of Top-10 items ranked by Bayesian Average.

---

## 4. Extended Analytical Modules

### 4.1. Market Basket Analysis & Cross-Selling
Module: `src/market_basket_analysis.py`
* **Approach:** Groups products reviewed by the same user on the same calendar day into a **basket** (yielding **$243,950$ multi-item baskets**).
* **Evaluation Metrics:**
  * **Support:** Frequency with which an item pair appears across baskets.
  * **Confidence:** Conditional probability $P(B \mid A)$ (share of buyers of A who also buy B).
  * **Lift:** Association strength relative to independent/random co-occurrence.
* **Sample Findings:** Surfaces tightly related product clusters (such as nail-art accessories):
  * Buyers of *Nail Art Dotting/Painting Pen* (`B004OHQR1Q`) frequently paired it with *Nail Striping Tape* (`B0069FDR96`, 161 co-occurrences, Lift = **49.9x**) and *Nail Art Brush Set* (`B006L1DNWY`, 137 co-occurrences, Lift = **52.8x**).
  * Mirrors "Frequently Bought Together" patterns on e-commerce storefronts.

---

### 4.2. Customer Segmentation & Churn Prevention (RFM Analysis)
Module: `src/rfm_segmentation.py`
* **Metrics:** Computes $R$ (Recency in days), $F$ (Frequency in orders), $M$ (estimated Monetary spend in USD), and $S$ (mean rating Satisfaction) across **1,210,271 customers**.

```text
[Hibernating (180-730 days)]    ██████████████████████    43.6%  (527,253 users)
[Promising (<= 180 days)]       ████████████              24.1%  (291,510 users)
[Churned (> 2 years)]           ██████████                20.2%  (244,513 users)
[Loyal Customers]               ██                         4.5%  ( 54,699 users)
[VIP Customers (Champions)]     ██                         4.0%  ( 48,121 users)
[At-Risk Customers]             ██                         3.7%  ( 44,175 users)
```

* **Notable Segments:**
  * **Champions (VIP - 4.0%):** Average spend **$\$147.20$**, average **$7.32$ orders**, active within the last **$78$ days**.
  * **At-Risk (3.7%):** Average $4.38$ orders, average spend $\$85.84$, average rating $4.21$ stars, but roughly $681$ days without a new interaction.

---

### 4.3. Out-of-Time Backtesting
To validate whether RFM segments separate future purchasing behavior:
* Split the dataset at cutoff $T_0$, 365 days prior to the end of the timeline.
* Assign segments using only data before $T_0$, then observe repeat purchases over the following 365 days:

```text
[Champions (VIP)]         █████████████████████    43.35% returned to purchase
[Loyal Customers]         ██████████████           29.71% returned to purchase
[At-Risk Customers]       ████████                 18.16% returned to purchase
[Promising Customers]     ██████                   13.97% returned to purchase
[Hibernating Customers]   ████                      9.96% returned to purchase
```

**Observation:** Champions returned to purchase at roughly **4.3x** the rate of Hibernating users, showing clear behavioral separation across the segments.

---

### 4.4. Temporal Dynamics Experiment (Time-Decay Implicit ALS)
A static model assigns equal weight to interactions regardless of age. This experiment applies **Exponential Half-Life Decay** directly to the confidence matrix:
$$c_{ui}(t) = (1 + \alpha \cdot r_{ui}) \cdot \max\left(0.1, 2^{-\frac{\Delta t}{t_{\text{half}}}}\right)$$

#### Comparison Results (5,000 Warm Users):
| Model Configuration | Half-Life ($t_{\text{half}}$) | Precision@10 | HitRate@10 | MAP@10 | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline ALS (No Decay)** | None | **`0.0362`** | **`36.20%`** | **`0.0166`** | 38.3s |
| **Time-Decay ALS (730 days)** | 2 years | `0.0358` | `35.80%` | `0.0161` | 37.6s |
| **Time-Decay ALS (365 days)** | 1 year | `0.0352` | `35.20%` | `0.0162` | 38.2s |
| **Time-Decay ALS (180 days)** | 6 months | `0.0350` | `35.00%` | `0.0151` | 40.3s |

**Takeaways:**
* **Domain Characteristics:** Unlike news or short-form video, beauty preferences (skin type, hair concerns, personal style) tend to remain **stable over 1 to 3 years**.
* **Data Sparsity:** Because Amazon Beauty is sparse (average 1.67 purchases per user), down-weighting older interactions aggressively (e.g., 6-month half-life) trims useful training signal and slightly reduces accuracy.

---

### 4.5. Sequential Next-Item Recommender
Module: `src/sequential_recommender.py`
* **Approach:** Models consecutive purchase transitions ($Item_t \rightarrow Item_{t+1}$) within a $1 \le \Delta t \le 90$ day window (extracting **$207,184$ sequential transitions**).
* **Model:** First-order Markov transition probability matrix:
  $$P(\text{Next} = j \mid \text{Current} = i) = \frac{\text{Count}(i \rightarrow j)}{\sum_k \text{Count}(i \rightarrow k)}$$

#### Representative Sequential Patterns:
1. **Styling Tools $\rightarrow$ Heat Protection Care:**
   * *HSI Ceramic Tourmaline Flat Iron* (`B001MA0QY2`) $\rightarrow$ *HSI Argan Oil Leave-in Conditioner* ($P = 6.7\%$, 23 repeat transitions).
2. **Topical Treatment $\rightarrow$ Internal Supplements:**
   * *Ultrax Labs Hair Surge* caffeine shampoo (`B007SZCG0C` - $\$48.99$) $\rightarrow$ *Ultrax Labs Hair Maxx* DHT-blocking supplement (`B00BFFQMBA` - $\$64.99$, 63 transitions).
   * *Phytoworx Organic Shampoo* (`B00B2B2VGW` - $\$74.99$) $\rightarrow$ *Phytoworx Hair Supplement* (`B00GG0THQ6` - $\$69.99$, 51 transitions).
3. **Deep Cleansing $\rightarrow$ Restoration:**
   * *Dead Sea Mud Facial Mask* (`B00IBS9QC6`) $\rightarrow$ *Dead Sea Mud Shampoo* (`B00JJVG6HC`, 26 transitions) and Vitamin C serum (`B00KWFDBKE`, 25 transitions).

---

## 5. Engineering Benchmarks

### 5.1. Storage Format & Memory Benchmark
Script: `benchmarks/benchmark_storage.py`  
Measured across 2,023,070 interactions to compare storage and lookup trade-offs:

| Storage Backend | Disk Size (MB) | Load Time (s) | RAM Usage (MB) | Point Query Latency (ms) |
| :--- | :---: | :---: | :---: | :---: |
| **NumPy (compressed `.npz`)** | 154.7 | **0.109** | **50.2** | 5.2748 |
| **SQLite (B-Tree index)** | **62.4** | **0.025** | **5.0** | **0.0326** |
| **Pandas (`read_csv`)** | 78.6 | 3.905 | 282.2 | 159.2839 |
| **Raw CSV (line scan)** | 78.6 | 6.746 | 622.2 | 88.4271 |

**Technical Notes:**
1. **Memory Footprint:** Primitive NumPy arrays used roughly 5.6x less RAM than a Pandas DataFrame (50.2 MB vs. 282.2 MB), avoiding Python wrapper overhead per element.
2. **Load Speed:** Reading compressed NumPy binary arrays was roughly 35x faster than parsing CSV with Pandas (0.109s vs. 3.905s).
3. **Point-Lookup Latency:** SQLite's B-Tree index retrieved a single product in 0.0326 ms, orders of magnitude faster than linear scanning over raw data.

---

### 5.2. Real-Time Serving Latency SLA
Script: `benchmarks/benchmark_latency.py`  
Latency percentiles (p50, p95, p99) measured across 500 random requests:

| Recommendation Service | p50 (ms) | p95 (ms) | p99 (ms) | Target SLA (< 10 ms) |
| :--- | :---: | :---: | :---: | :---: |
| **Cold Fallback (In-Memory)** | 0.0001 | 0.0001 | 0.0001 | PASS (< 0.001 ms) |
| **Sequential Next-Item (Markov)** | 0.0028 | 0.0169 | 1.0608 | PASS (~1.06 ms) |
| **Metadata Lookup (SQLite Index)** | 0.1125 | 0.1288 | 0.1566 | PASS (< 0.2 ms) |
| **Basket Combo (Apriori Rules)** | 0.1261 | 0.1432 | 0.2322 | PASS (< 0.3 ms) |

Each tested endpoint stayed below 1.1 ms at p99, fitting comfortably within a 10 ms backend latency target.

---

## 6. Real-Time Serving Layer (FastAPI & Docker)

The project exposes a RESTful API built with **FastAPI** (`api/app.py`), backed by in-memory pre-computed caches loaded at startup:

### Key Endpoints
* `GET /health`: Reports service status and current process memory usage.
* `GET /recommend/{user_id}?top_k=10`: Routes users by segment—returning Bayesian Average recommendations for cold users and personalized results for warm users.
* `GET /next-item/{asin}?top_k=5`: Returns likely next items in a beauty routine (Sequential Next-Item).
* `GET /basket-combo/{asin}?top_k=3`: Returns commonly co-purchased items (Frequently Bought Together).

### Quick Start with Docker
```bash
# 1. Build the image
docker build -t beauty-recsys -f api/Dockerfile .

# 2. Run the container
docker run -d -p 8000:8000 --name recsys-service beauty-recsys

# 3. Verify health endpoint
curl http://localhost:8000/health
# Or inspect the Swagger UI at: http://localhost:8000/docs
```

Or using Docker Compose:
```bash
docker compose up -d
```

---

## 7. Architecture Decision Records (ADRs)

### ADR-01: From Course Constraint to Resource Optimization (NumPy vs. Pandas)
* **Context:** The original course assignment required handling data with pure NumPy, avoiding higher-level libraries such as Pandas.
* **Data Engineering Perspective:** Operating on C-contiguous primitive arrays (`int8`, `int32`) avoids Python object wrapper overhead, cutting RAM usage by roughly 82% and speeding up load time by roughly 35x. This translates well to designing lightweight ingestion workers in memory-constrained environments.

### ADR-02: Decoupling Metadata Storage with a SQLite B-Tree Index
* **Context:** The raw compressed product metadata archive (`meta_Beauty.json.gz`) is 94.5 MB of JSON. Scanning it on demand to display titles and prices takes more than 8 seconds.
* **Decision:** Converted and indexed 259,204 products into SQLite (`products_metadata.db`, 62 MB). When the API hydrates product details, disk lookup completes in roughly 0.03 ms.

### ADR-03: Offline-to-Online (O2O) Serving Architecture
* **Context:** Running ALS factorization or Apriori rule mining over 2 million rows takes tens of seconds to several minutes of CPU time, making on-the-fly execution unsuitable for live requests.
* **Decision:** Separated offline training (periodic batch pipeline) from online serving (in-memory key-value lookup). The API reads pre-computed tables and maintains p99 latency under 1.1 ms.

---

## 8. Project Structure

```text
22120210/
├── data/
│   ├── raw/
│   │   ├── ratings_Beauty.csv           # Raw 2M+ interaction ratings
│   │   └── meta_Beauty.json.gz          # Raw metadata from Stanford SNAP (94.5 MB)
│   └── processed/
│       ├── dataset.npz                  # Encoded NumPy arrays (user_idx, prod_idx, ...)
│       └── products_metadata.db         # SQLite DB of 259k products: title, price, image (62 MB)
├── notebooks/
│   ├── 01_data_exploration.ipynb        # EDA, preprocessing, NumPy vectorization, Bayesian Average
│   ├── 02_preprocessing.ipynb           # Preprocessing notes
│   └── 03_modeling.ipynb                # ALS training, 5-Core benchmark, hybrid model, RFM backtest
├── src/
│   ├── enrich_metadata.py               # Product metadata build & lookup module
│   ├── market_basket_analysis.py        # Association rules & Frequently Bought Together
│   ├── rfm_segmentation.py              # RFM segmentation for 1.2M users & churn analysis
│   └── sequential_recommender.py        # Sequential next-item transitions (Markov model)
├── benchmarks/
│   ├── benchmark_storage.py             # Storage & RAM comparison (NumPy vs Pandas vs SQLite vs CSV)
│   └── benchmark_latency.py             # Real-time serving latency SLA benchmark (p50, p95, p99)
├── api/
│   ├── app.py                           # FastAPI serving layer
│   └── Dockerfile                       # Microservice container definition
├── docker-compose.yml                   # Docker Compose service configuration
├── requirements.txt                     # Python dependencies
└── README.md                            # Project documentation
```

---

## 9. Setup & Usage

### Environment Setup
Python 3.9+ inside a virtual environment is recommended:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run Analysis & Modeling Notebooks
```bash
jupyter notebook notebooks/01_data_exploration.ipynb
jupyter notebook notebooks/03_modeling.ipynb
```

### Run Standalone Modules
```bash
# 1. Look up details for a specific product
python src/enrich_metadata.py B00GJX58PE

# 2. Market basket analysis & cross-sell suggestions (Frequently Bought Together)
python src/market_basket_analysis.py --asin B004OHQR1Q

# 3. RFM segmentation & 360-degree customer profile lookup
python src/rfm_segmentation.py --user-id A00338282E99B8OR2JYTZ

# 4. Sequential next-item recommendation
python src/sequential_recommender.py

# 5. Run storage & RAM benchmark
python benchmarks/benchmark_storage.py

# 6. Run real-time serving latency SLA benchmark
python benchmarks/benchmark_latency.py

# 7. Start the FastAPI recommendation microservice
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

---

## 10. Author

* **Author:** Le Vo Nhat Minh
* **Student ID:** 22120210
* **Class:** CQ2023/21 - Faculty of Information Technology, University of Science, VNU-HCM.

---

## 11. Citations

1. Hu, Y., Koren, Y., & Volinsky, C. (2008). Collaborative Filtering for Implicit Feedback Datasets. IEEE International Conference on Data Mining (ICDM 2008), pp. 263-272.
2. McAuley, J., Targett, C., Shi, Q., & van den Hengel, A. (2015). Image-based Recommendations on Styles and Substitutes. ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR 2015).
3. He, R., & McAuley, J. (2016). Ups and Downs: Modeling the Visual Evolution of Fashion Trends with One-Class Collaborative Filtering. International World Wide Web Conference (WWW 2016), pp. 507-517.
4. Amazon Product Review & Metadata Dataset (Beauty Category) - Stanford Network Analysis Project (SNAP) & Julian McAuley Lab, University of California, San Diego (UCSD).
