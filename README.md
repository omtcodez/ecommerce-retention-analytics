# E-Commerce Customer Retention, A/B Experimentation & Uplift Analytics Platform

![Python](https://img.shields.io/badge/Python-3.13-blue)
![SQL](https://img.shields.io/badge/SQL-DuckDB-yellow)
![ML](https://img.shields.io/badge/XGBoost-SHAP-green)
![BI](https://img.shields.io/badge/Looker%20Studio-Live%20Dashboard-orange)

> **[View Live Interactive Looker Studio Dashboard]([https://datastudio.google.com/reporting/b5a89290-7286-42b3-8193-e4c51ac27a06])**

---

## Executive Summary
Using the **Brazilian E-Commerce Public Dataset by Olist** (9 relational tables, **99,441 raw orders**), this end-to-end Data Science & Analytics platform diagnoses customer satisfaction and retention bottlenecks (**3.00%** repeat-purchase rate), quantifies the causal impact of delivery SLA breaches, designs a statistically powered A/B retention experiment, and deploys a calibrated **XGBoost + SHAP** risk model paired with a **Profit/ROI optimization curve**.

### Key Business Findings
* **SQL Data Engineering:** Built a zero-fan-out analytical data mart across **96,470 delivered orders** and **93,350 unique customers** (`customer_unique_id`), tracking monthly cohort retention and 5-tier **RFM customer segments**.
* **Statistical Validation:** Proved that delivery SLA breaches (**8.11%** of orders) trigger a **+48.20 pp surge in dissatisfaction** (low-review rate rises from **17.26%** to **65.46%**, $p < 0.0001$, Cramér's V = **0.3203**). Also verified that 1st-order review score alone has no statistically significant impact on baseline repeat buying (**3.02%** vs **2.96%**, $p = 0.649$), proving retention requires proactive lifecycle intervention rather than passive post-order surveys.
* **Experimentation:** Designed a stratified A/B test across **7,771** eligible late-delivery customers (80% power, $\alpha = 0.05$, `2,399` minimum per arm) and confirmed balanced randomization ($p = 0.6471$) with a simulated **+3.29% absolute conversion lift** ($p = 3.25 \times 10^{-11}$).
* **Decision Science (ROI):** Outperformed Logistic Regression (**0.3885 vs 0.3509 PR-AUC**; **0.1276 vs 0.1908 Brier score**) using calibrated XGBoost, and showed via unit-economics modeling that blanket R$15 discounting loses **-R$319,380**, whereas risk-threshold gating recovers **+R$319,440** in prevented margin loss (`R$59` net positive at `pred_risk >= 0.90`).

---

## Architecture & Tech Stack
* **SQL & Data Warehouse:** DuckDB (CTEs, Window Functions `NTILE`, `DATE_TRUNC`, `ARG_MAX`)
* **Statistical Inference & Experimentation:** SciPy, Statsmodels (`Mann-Whitney U`, `Chi-Square`, `NormalIndPower`, `proportions_ztest`)
* **Machine Learning & Explainability:** Scikit-learn, XGBoost, `CalibratedClassifierCV` (Isotonic), SHAP (`TreeExplainer`)
* **Cloud BI & Reporting:** Google Colab -> Google Sheets (`gspread`) -> **Google Looker Studio**

```text
Raw Olist CSVs (9 Tables, 99,441 Orders)
        │
        ▼
[01_sql_data_mart.ipynb] ──► DuckDB SQL Mart (cohort_retention, order_master, customer_rfm)
        │
        ├──► [02_eda_hypothesis_testing.ipynb] ──► Mann-Whitney U & Chi-Square SLA Validation
        ├──► [03_ab_experiment_simulation.ipynb] ─► Power Analysis, Stratified A/B & Z-Test
        └──► [04_ml_shap_roi_export.ipynb] ──────► Temporal XGBoost + SHAP + Profit Curve
                                                         │
                                                         ▼
                                            Google Sheets ──► Live Looker Studio Dashboard
```

---

## 1. SQL Data Engineering (`notebooks/01_sql_data_mart.ipynb`)
* **Entity Resolution:** In Olist, `customer_id` is generated per order; all retention and RFM pipelines aggregate strictly on `customer_unique_id` (**93,350 unique buyers** across **96,470 delivered orders**).
* **Fan-Out Prevention:** Pre-aggregated `order_items` (112,650 rows), `order_payments` (103,886 rows), `order_reviews` (99,224 rows), and deduplicated `geolocation` (1,000,163 rows) inside SQL CTEs before joining to `orders`.
* **RFM Segmentation:** Computed Recency, Frequency, and Monetary quintiles via `NTILE(5) OVER (...)` to segment customers into *Champions*, *High-Value Recent*, *At-Risk High-Value*, *Hibernating*, and *Regular*.

---

## 2. Statistical Hypothesis Testing (`notebooks/02_eda_hypothesis_testing.ipynb`)

| Hypothesis Tested | Statistical Test | Observed Result | Significance |
| :--- | :--- | :--- | :--- |
| Late delivery lowers review scores | Mann-Whitney U (non-parametric) | Mean review drops from **4.29** to **2.57** | $p < 0.0001$ |
| Late delivery triggers low reviews ($\le 3\star$) | Chi-Square + Cramér's V | Dissatisfaction jumps from **17.26%** to **65.46%** (**+48.20 pp**) | $p < 0.0001$, $V = 0.3203$ |
| Bad 1st order lowers repeat buying | Chi-Square of Independence | Repeat rate: **3.02%** vs **2.96%** (**-2.2%** relative, null result) | $p = 0.649$ |

![Hypothesis Testing Results]

<img width="2400" height="900" alt="hypothesis_tests" src="https://github.com/user-attachments/assets/e1776fcc-14c9-4e83-99ea-962da0cd52b0" />


---

## 3. Stratified A/B Experiment Design (`notebooks/03_ab_experiment_simulation.ipynb`)
To evaluate whether a targeted **10% shipping-waiver voucher** recovers late-delivery customers:
* **Power Analysis:** Across **7,771** eligible customers (baseline conversion **4.61%**), detecting a `+40%` relative lift (`6.45%`) at $\alpha = 0.05$ and $80\%$ power required **2,399** customers per arm.
* **Stratified Randomization & Balance Check:** Randomly assigned Control (`n = 3,914`) and Treatment (`n = 3,857`) stratified by `rfm_segment`. Confirmed balanced covariates (`rfm_segment` Chi-square $p = 0.6471$; mean LTV `R$181.67` vs `R$182.27`).
* **Simulated Experiment Results:** Control **3.58%** vs. Treatment **6.87%** (**+3.29%** absolute lift, 95% CI: `[2.31%, 4.28%]`, $Z = 6.532$, $p = 3.25 \times 10^{-11}$).

![A/B Test Results]

<img width="1200" height="900" alt="ab_test_results" src="https://github.com/user-attachments/assets/d9ea337f-f036-4b53-8964-83950478e79d" />


---

## 4. Leakage-Free ML Modeling, SHAP & ROI Optimization (`notebooks/04_ml_shap_roi_export.ipynb`)

### Feature Engineering & Temporal Validation
* **Zero Data Leakage:** Trained on **70,581 orders** (`< 2018-05-01`, 22.52% low-review rate) and evaluated strictly on future orders (**25,242 orders** `>= 2018-05-01`, 17.18% low-review rate).
* **Domain Features:** Engineered **Haversine geospatial distance (km)** between seller and customer zip codes, `delivery_ratio` (`actual / estimated`), `freight_ratio`, and expanding-window **`seller_hist_late_rate` / `seller_hist_low_review_rate`** computed strictly over prior orders.

### Model Benchmark (Temporal Test Set)
| Model | ROC-AUC | PR-AUC | Brier Score (Calibration) |
| :--- | :---: | :---: | :---: |
| Logistic Regression (Scaled, Balanced) | 0.6783 | 0.3509 | 0.1908 |
| **Calibrated XGBoost (Isotonic)** | **0.6806** | **0.3885** | **0.1276** |

![Model Evaluation]

<img width="2400" height="900" alt="model_evaluation" src="https://github.com/user-attachments/assets/b67a3276-32c5-411a-a4db-ac60362e9cc8" />


### SHAP Explainability (Global & Local)
Global beeswarm and single-order waterfall explanations confirm that **delivery delay days, delivery ratio, freight-to-price ratio, and historical seller quality** are the dominant drivers of order dissatisfaction.

| Global Feature Impact | Single High-Risk Order Explanation |
| :---: | :---: |
| <img width="1556" height="1236" alt="shap_summary" src="https://github.com/user-attachments/assets/e72f9f27-25a1-4cac-a013-c2453ace3bf0" />
 | <img width="2049" height="1187" alt="shap_waterfall" src="https://github.com/user-attachments/assets/7ac1e25d-0e6b-416f-b41d-b165dddcd7d1" />
|

### Profit / ROI Threshold Optimization
Evaluating net expected profit across calibrated risk thresholds (`R$15` voucher cost, `30%` gross margin, `25%` recovery rate):
* **Blanket Campaign (All 25,242 Orders):** **-R$319,380** net loss (proving untargeted vouchering destroys unit economics on average ~R$160 baskets).
* **Optimal Cutoff (`pred_risk >= 0.90` — Top 0.1% High-Risk Orders):** **R$59** net profit (**+R$319,440** net savings over blanket targeting).

![Profit Curve]

<img width="1600" height="900" alt="profit_curve" src="https://github.com/user-attachments/assets/1dcff74b-e800-451f-9f25-c64290b45d0b" />


---

## How to Reproduce
1. Download the [Olist E-Commerce Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) into `data/`.
2. Run notebooks `01` through `04` sequentially in Google Colab (or locally with `duckdb`, `xgboost`, `shap`, `scipy`, `statsmodels`).
3. Connect the exported Google Sheet to Looker Studio to view or clone the interactive report.
