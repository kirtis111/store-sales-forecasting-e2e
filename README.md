# Store Sales Forecasting — End-to-End Machine Learning Project

End-to-end retail sales forecasting system built with a production mindset — from data validation and feature engineering to model explainability, batch inference, API serving, and CI.

This project demonstrates how historical sales, calendar effects, and macro-economic indicators can be used to forecast weekly store sales and support inventory, staffing, and promotion planning decisions.

---

## Problem Statement

Retail teams require accurate **weekly sales forecasts** at the store level to:

* avoid stock-outs during high-demand periods,
* reduce over-stocking during low-demand weeks,
* plan staffing and promotions effectively.

Sales patterns are influenced not only by historical trends, but also by **holidays** and **macroeconomic drivers** such as fuel price, CPI, and unemployment.

---

## Dataset

* Historical Walmart weekly sales data
* Granularity: **Store × Week**
* Features include:
  * Historical sales
  * Holiday indicator
  * Temperature
  * Fuel price
  * CPI
  * Unemployment

*(Raw data is excluded from the repository for cleanliness and reproducibility.)*

---

## Modeling Approach

### Data & Features

* Strict **data validation** (schema checks, date parsing, duplicates, constraints)
* Leakage-safe  **time-series features** :
  * Lag features (1, 2, 4, 8 weeks)
  * Rolling averages (4, 8 weeks)
  * Calendar features (year, month, week of year)

### Models

* **Baseline:** Seasonal naive (last-week sales)
* **Final model:** LightGBM regression

### Evaluation Strategy

* **Time-based train / validation / test split**
* Metrics aligned with retail decision-making:
  * **WAPE (Weighted Absolute Percentage Error)**
  * RMSE
* Error slicing by:
  * Store
  * Holiday vs non-holiday weeks

---

## Results

| Metric                        | Value           |
| ----------------------------- | --------------- |
| **Test WAPE (overall)** | **3.53%** |
| Non-holiday WAPE              | 3.42%           |
| Holiday WAPE                  | 4.81%           |

**Key Insight:**

Holiday weeks exhibit higher forecast error due to demand spikes, highlighting the need for special handling in retail planning.

---

## Model Explainability (SHAP)

SHAP was used to interpret model behavior at both **global** and **local** levels.

### Key Findings

* Recent sales momentum (lag & rolling features) is the strongest driver of forecasts.
* Holiday flag increases variance and uncertainty.
* Macroeconomic indicators act as secondary stabilizing signals.

**Artifacts generated:**

* Global feature importance (bar plot)
* SHAP beeswarm plot
* Local explanation for an individual store-week prediction

All explainability outputs are saved under `docs/shap/`.

---

## Inference & Serving

### Batch Inference

* Generates CSV forecasts for the most recent weeks
* Output: `batch_predictions.csv`

<pre class="overflow-visible! px-0!" data-start="3025" data-end="3074"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(--spacing(9)+var(--header-height))] @w-xl/main:top-9"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre! language-bash"><span><span>python -m src.inference.predict_batch
</span></span></code></div></div></pre>

### API (FastAPI)

A lightweight REST API for real-time predictions.

<pre class="overflow-visible! px-0!" data-start="3145" data-end="3195"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(--spacing(9)+var(--header-height))] @w-xl/main:top-9"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre! language-bash"><span><span>uvicorn src.inference.api:app --reload
</span></span></code></div></div></pre>

Health check:

<pre class="overflow-visible! px-0!" data-start="3211" data-end="3234"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(--spacing(9)+var(--header-height))] @w-xl/main:top-9"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre! language-bash"><span><span>GET /health
</span></span></code></div></div></pre>

Prediction:

<pre class="overflow-visible! px-0!" data-start="3248" data-end="3273"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(--spacing(9)+var(--header-height))] @w-xl/main:top-9"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre! language-bash"><span><span>POST /predict
</span></span></code></div></div></pre>

---

## Business Demo (Streamlit)

A Streamlit dashboard enables non-technical stakeholders to:

* Select a store
* Compare **actual vs predicted sales**
* View recent forecasts and error slices

<pre class="overflow-visible! px-0!" data-start="3473" data-end="3519"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(--spacing(9)+var(--header-height))] @w-xl/main:top-9"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre! language-bash"><span><span>streamlit run app/streamlit_app.py
</span></span></code></div></div></pre>

---

## Engineering & Quality

* Clean, modular project structure
* Reproducible pipelines
* **GitHub Actions CI** :
* Ruff linting
* Pytest smoke tests
* Defensive coding to avoid silent failures

---

## Project Structure

<pre class="overflow-visible! px-0!" data-start="3756" data-end="4165"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(--spacing(9)+var(--header-height))] @w-xl/main:top-9"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre!"><span><span>store-sales-forecasting-e2e/
├── src/
│   ├── data/         </span><span># ingestion & validation</span><span>
│   ├── features/     </span><span># feature engineering</span><span>
│   ├── models/       </span><span># training, evaluation, SHAP</span><span>
│   └── inference/    </span><span># batch + API inference</span><span>
├── app/              </span><span># Streamlit dashboard</span><span>
├── docs/             </span><span># evaluation & SHAP artifacts</span><span>
├── tests/            </span><span># CI-safe tests</span><span>
├── .github/workflows </span><span># GitHub Actions CI</span><span>
</span></span></code></div></div></pre>

## This project demonstrates:

* End-to-end **ML lifecycle ownership**
* Retail-focused metric selection and error analysis
* Production-style inference (batch + API)
* Explainable ML for stakeholder trust
* Engineering discipline through CI and clean structure

Feel free to reach out if you’d like to discuss modeling decisions, evaluation strategy, or production trade-offs.
