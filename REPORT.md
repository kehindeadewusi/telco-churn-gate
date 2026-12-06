# Telco Customer Churn — Retention Management

## Table of Contents

- [Introduction](#introduction)
- [Business Objectives](#business-objectives)
- [Problem Framing & Key EDA Findings](#problem-framing--key-eda-findings)
- [Model Results & Business Evaluation](#model-results--business-evaluation)
- [High-Risk Retention Personas](#high-risk-retention-personas)
- [Recommended Hybrid Campaign](#recommended-hybrid-campaign)
- [Deployment & Quality Gate](#deployment--quality-gate)
- [Next Steps & Limitations](#next-steps--limitations)

---

## Introduction

**Group EDSB26 G3 — Enterprise Data Science Bootcamp (NOVA IMS)**

| Name | Student Number | Email |
|---|---:|---|
| Alice Vieitas | 20251708 | 20251708@novaims.unl.pt |
| Kehinde Adewusi | 20251105 | 20251105@novaims.unl.pt |
| Nuno Pinto | 20251906 | 20251906@novaims.unl.pt |
| Pedro Fonseca | 20251716 | 20251716@novaims.unl.pt |

---

## Business Objectives

The Head of Customer Retention needs a practical way to decide **which existing customers to contact first** and **which retention offer to use** within limited outreach capacity. Because acquiring new customers costs significantly more than retaining existing ones, the solution ranks customers by churn risk and groups high-risk accounts into actionable retention personas.

### Scope & Assumptions
- **Core population:** **6,589 existing customers** (`Customer Status` = `Churned` or `Stayed`) from the Q3 California snapshot, excluding `454` newly `Joined` customers.
- **Observed churn:** **1,869 churned (28.4%)** vs. **4,720 stayed (71.6%)**.
- **Output:** A Yes/No churn flag plus a churn probability score used to prioritize limited call-center and digital outreach capacity.

---

## Problem Framing & Key EDA Findings

This is a **supervised binary classification** problem trained in batch mode on pre-churn customer attributes. Because the target is imbalanced (**28.4% churn**), we use **Average Precision (PR-AUC)** as the primary ranking metric, paired with **Recall** (churners caught) and **Precision** (hit rate on flagged contacts).

### Key Exploratory Findings (Q3 Snapshot)
- **Contract & tenure concentration:** Month-to-Month contracts account for **88.6% of all churners** (1,655 of 1,869), peaking at **81.3% churn** in the first 6 months (`n = 959`).
- **Service & protection gaps:** **Fiber Optic** customers show the highest churn (**42.1%** vs. 28.4% overall). Among internet subscribers, churn is **44.5% without Premium Tech Support** vs. **15.5% with it** (2.9× higher).
- **Reported churn drivers:** **Competitor** offers are the #1 retrospective churn reason (**45.0%**), followed by Attitude (16.8%), Dissatisfaction (16.2%), and Price (11.3%).

---

## Model Results & Business Evaluation

We benchmarked candidate models using 5-fold stratified cross-validation (including an unrestricted Decision Tree to quantify overfitting), tuned the top 3 models optimizing PR-AUC, and evaluated the winner **once** on the untouched 20% held-out test set (`n = 1,318`; 374 actual churners).

### Selected Model — Held-Out Test Performance
- **Selected model:** Tuned `GradientBoostingClassifier` (CV-tuned threshold = `0.373`)
- **Average Precision (PR-AUC):** **87.92%** (vs. 28.4% random baseline — **3.1× lift**)
- **ROC-AUC:** **93.42%**
- **Recall:** **78.34%** (catches **293 of 374** real churners)
- **Precision:** **75.13%** (**3 out of 4** flagged contacts are actual churners; 97 false positives)
- **F1-Score:** **0.7670**

### Data Safeguards & Robustness
- **No hindsight leakage:** Post-churn fields (`Customer Status`, `Churn Value`, `Churn Score`, `CLTV`, `Satisfaction Score`, `Churn Category`, `Churn Reason`) and `Customer ID` are excluded; all preprocessing is fit on training folds only.
- **Restricted-feature stress test:** Removing tenure, referrals, and cumulative usage totals lowers validation AP from **88.1% to 77.8%** (−10.2 pp), still **+49.4 pp above random baseline**.

### Business Targeting Performance
- **Lift over simple business rule:** At **20% outreach capacity** (263 contacts on validation), Gradient Boosting reaches **235 churners vs. 179** by the rule (**+56 extra churners, +31%**). At **30% capacity**, it reaches **79.4%** of all churners (297 of 374). On the operational holdout at `K = 300`, it reaches **258 vs. 212** (+46, +21.7%).
- **Volume vs. revenue trade-off (Top 10% / 131 calls):** Gradient Boosting reaches **+9 more churners** (131 vs. 122; $8,432/mo covered), whereas Logistic Regression covers **+12.1% more monthly charges** ($9,452/mo; +$1,020/mo). Ranking by `Risk × Monthly Bill` lets the team align directly with revenue KPIs.

---

## High-Risk Retention Personas

We clustered the **1,966 high-risk customers** flagged by the model (`29.8%` of existing customers; **$151.7k/mo** in monthly charges, or **$1.82M annualized**) using 7 pre-churn features (`telco/scripts/churn_clustering.py`), then checked retrospective churn reasons afterward:

| Persona | Customers | Actual Churn | Avg Tenure | Avg Monthly Bill | Monthly $ at Risk | Share of $ at Risk | Recommended Action |
|---|---:|---:|---:|---:|---:|---:|---|
| **New Unprotected Fiber** | 878 | 80.1% | 10.1 mo | $80.2 | **$70,402** | **46.4%** | **Priority calls:** free Tech Support / Online Security trial + 1-year contract offer |
| **High-Value Power Users** | 624 | 69.4% | 32.9 mo | **$97.6** | **$60,890** | **40.1%** | **VIP outreach:** loyalty discount or price-lock to move off Month-to-Month |
| **Early Low-Spend Non-Fiber** | 464 | **86.0%** | 7.3 mo | $44.0 | $20,426 | 13.5% | **Low-cost digital outreach** (email/SMS or Fiber upgrade) — reserve agent calls for Fiber |

Two Fiber-associated personas concentrate **76.4% of flagged customers** and **86.5% ($131.3k/mo)** of flagged monthly revenue. Competitor offers are the #1 churn driver across all three groups (41%–49%).

---

## Recommended Hybrid Campaign

To balance reach and outreach cost, we recommend **Option C (Hybrid)** — concentrating costly agent calls on the top 10% highest-risk accounts and using scalable digital outreach for the next 20%:

| Option | Strategy & Channel | Capacity | Contacts | Churners Reached | Hit Rate | Coverage | Relative Cost |
|---|---|---:|---:|---:|---:|---:|---|
| **A** | Precision — Personalized calls | 10% | 131 | 131 | 100.0% | 35.0% | High / contact |
| **B** | Mass — Digital outreach only | 30% | 395 | 297 | 75.2% | 79.4% | Low / contact |
| **C (Recommended)** | **Hybrid — Calls + Digital** | **10% + 20%** | **395** | **297** | **75.2%** | **79.4%** | **Balanced** |

Option C reaches **+166 additional churners** compared with 10% calls alone while keeping outreach scalable.

---

## Deployment & Quality Gate

- **Automated CI/CD & Quality Gate:** GitHub Actions runs **26/26 automated tests** (schema, data integrity, preprocessing, inference, quality gate) and **4/4 statistical release gates** (`AP ≥ 80%`, `Precision ≥ 60%`, `Recall ≥ 65%`, above baseline) before publishing to Hugging Face.
- **Live Retention Scoring App:** Deployed on Hugging Face Spaces (`https://tinyurl.com/telco-edsb26-g3`) supporting both single-customer risk checks and batch CSV campaign uploads.

---

## Next Steps & Limitations

### Recommended 4-Stage Pilot Roadmap
1. **Validate prospectively (Weeks 1–2):** Score fresh quarterly data to confirm live feature availability, calibration, and persona stability.
2. **Run controlled A/B tests (Weeks 3–8):** Randomize within each risk tier and persona (proposed hybrid offers vs. business-as-usual control).
3. **Measure net financial impact (Weeks 9–12):** Track incremental retention lift, call/incentive costs, and net contribution margin by channel.
4. **Monitor and scale (Quarter 2+):** Track drift and campaign KPIs automatically; scale spend only where positive incremental ROI is proven.

### Limitations
- **Single Q3 snapshot:** Without multi-quarter history, EDA patterns reflect historical associations rather than proven causality and require prospective drift monitoring.
- **Reaching a churner is not keeping one:** Historical capacity and revenue exposure metrics measure churners *reached*, not guaranteed churners *retained*. True retention lift and ROI must be verified through the controlled A/B pilot.
