# Store Sales Forecasting - End-to-End Machine Learning Project

End-to-end retail sales forecasting system built with a production mindset — from data validation and feature engineering to model explainability, batch inference, API serving, and CI.

This project demonstrates how historical sales, calendar effects, and macro-economic indicators can be used to forecast weekly store sales and support inventory, staffing, and promotion planning decisions.

---

## Problem Statement

Retail teams require accurate weekly sales forecasts at the store level to:

* avoid stock-outs during high-demand periods,
* reduce over-stocking during low-demand weeks,
* plan staffing and promotions effectively.

Sales patterns are influenced not only by historical trends, but also by holidays and macroeconomic drivers such as fuel price, CPI, and unemployment.

---

## Dataset

* Historical Walmart weekly sales data
* Granularity: Store × Week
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

* Strict data validation (schema checks, date parsing, duplicates, constraints)
* Leakage-safe  time-series features :
  * Lag features (1, 2, 4, 8 weeks)
  * Rolling averages (4, 8 weeks)
  * Calendar features (year, month, week of year)

### Models

* **Baseline:** Seasonal naive (last-week sales)
* **Final model:** LightGBM regression

### Evaluation Strategy

* Time-based train / validation / test split
* Metrics aligned with retail decision-making:
  * WAPE (Weighted Absolute Percentage Error)
  * RMSE
* Error slicing by:
  * Store
  * Holiday vs non-holiday weeks

---

## Results

| Metric                        | Value           |
| ----------------------------- | --------------- |
| Test WAPE (overall)           | 3.53%           |
| Non-holiday WAPE              | 3.42%           |
| Holiday WAPE                  | 4.81%           |

**Key Insight:**

Holiday weeks exhibit higher forecast error due to demand spikes, highlighting the need for special handling in retail planning.

---

## Model Explainability (SHAP)

SHAP was used to interpret model behavior at both global and local levels.

### Key Findings

* Recent sales momentum (lag & rolling features) is the strongest driver of forecasts.
* Holiday flag increases variance and uncertainty.
* Macroeconomic indicators act as secondary stabilizing signals.

**Artifacts generated:**

* Global feature importance (bar plot)
  <img width="1200" height="975" alt="shap_global_importance" src="https://github.com/user-attachments/assets/0fae436f-8e89-4970-a46b-c432d5c5ab23" />


* SHAP beeswarm plot
  <img width="1200" height="825" alt="shap_beeswarm" src="https://github.com/user-attachments/assets/f011d436-a9cf-4522-8d65-128a185206c5" />


* Local explanation for an individual store-week prediction
* <img width="1200" height="975" alt="shap_local_example" src="https://github.com/user-attachments/assets/83fbd3b1-8f86-4483-bf24-38ab7dbe36ba" />


All explainability outputs are saved under `docs/shap/`.

---

## Inference & Serving

### Batch Inference

* Generates CSV forecasts for the most recent weeks
* Output: `batch_predictions.csv`

<pre class="overflow-visible! px-0!" data-start="3025" data-end="3074"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(--spacing(9)+var(--header-height))] @w-xl/main:top-9"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre! language-bash"><span><span>python -m src.inference.predict_batch
</span></span></code></div></div></pre>

![batch_predictions](https://github.com/user-attachments/assets/3b405ef0-046a-4fd6-9154-b80d7fb46836)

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

![Store sales prediction_fastapi_2](https://github.com/user-attachments/assets/35c160e9-366f-4f1d-8ce3-959ca5d7bf60)

![Store sales prediction_fastapi_1](https://github.com/user-attachments/assets/e1dfc1ac-97aa-461a-bb97-a86d4da99fc9)

---

## Business Demo (Streamlit)

A Streamlit dashboard enables non-technical stakeholders to:

* Select a store
* Compare actual vs predicted sales
* View recent forecasts and error slices

<pre class="overflow-visible! px-0!" data-start="3473" data-end="3519"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(--spacing(9)+var(--header-height))] @w-xl/main:top-9"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre! language-bash"><span><span>streamlit run app/streamlit_app.py
</span></span></code></div></div></pre>

![Streamlit_demo_1](https://github.com/user-attachments/assets/8a0e9088-8471-4e93-a498-5b8a32e8a2e2)
![Streamlit_demo_2](https://github.com/user-attachments/assets/b6c64ffb-0ebf-410b-87a9-7b4f16136228)

---

## Engineering & Quality

* Clean, modular project structure
* Reproducible pipelines
* GitHub Actions CI
* Ruff linting
* Pytest smoke tests
* Defensive coding to avoid silent failures

![Github CI actions](https://github.com/user-attachments/assets/7496930d-42e7-4c0e-9b94-b9d36c5d34ea)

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

* End-to-end ML lifecycle ownership
* Retail-focused metric selection and error analysis
* Production-style inference (batch + API)
* Explainable ML for stakeholder trust
* Engineering discipline through CI and clean structure

Feel free to reach out if you’d like to discuss modeling decisions, evaluation strategy, or production trade-offs.
